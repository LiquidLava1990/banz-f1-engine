#![forbid(unsafe_code)]

mod anthropic;
pub mod context_slot;
pub mod media_passthrough;
mod metrics;
mod metrics_encoder;
mod openai;
mod protocol;
mod ui;

use std::{
    future::{Future, IntoFuture},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::DefaultBodyLimit,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    serve::ListenerExt,
};
use resin_core::logprobs::DEFAULT_MAX_TOP_LOGPROBS;
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

pub use metrics::{
    MetricsEndpoint, MetricsPublishError, decode_metrics, encode_metrics, metrics_text,
};
pub use context_slot::ContextLimit;
pub use media_passthrough::ImageLimits;
pub use metrics_encoder::{MetricsEncodeError, MetricsEncoder};
pub use protocol::{
    ConversationRequest, FIRST_USER_PREFIX_BYTES_KEY, FinishReason, GeneratedTokenLogprob,
    GenerationEvent, GenerationJob, TokenLogprob, first_user_array_prefix_bytes,
};

pub const EVENT_QUEUE_CAPACITY: usize = 64;

/// Schedule counting without blocking the HTTP handler, then reply through the sender.
pub type TokenCounter =
    Arc<dyn Fn(ConversationRequest, oneshot::Sender<Result<usize, String>>) + Send + Sync>;

/// Static configuration for HTTP route handlers.
#[derive(Clone, Debug)]
pub struct RouteConfig {
    /// Enable OpenAI API endpoints (/v1/responses, /v1/chat/completions).
    pub enable_openai: bool,

    /// Enable Anthropic API endpoints (/v1/messages).
    pub enable_anthropic: bool,

    /// Enable the demo web UI at the root path (/).
    pub enable_demo: bool,

    /// Allow passing "priority" in the request to control scheduling order.
    pub enable_priority_scheduling: bool,

    /// Number of attention data-parallel replicas.
    pub routed_dp_size: usize,

    /// The hosting engine's shared limit on token-score alternatives.
    pub max_top_logprobs: u32,

    /// Input types accepted by the configured recipe.
    pub input_modalities: Vec<String>,

    /// Maximum context length configured on the hosting engine.
    pub context_length: u32,

    /// Pass images through to the engine (`media_passthrough`); off keeps text notes.
    pub image_passthrough: bool,

    /// Count, byte and pixel limits for passed-through images.
    pub image_limits: ImageLimits,

    /// Other model names accepted as the served model (switchover aliases).
    pub model_aliases: Vec<String>,

    /// Prompt limit with an optional long-context slot; `None` admits every prompt.
    pub context_limit: Option<ContextLimit>,
}

impl Default for RouteConfig {
    fn default() -> Self {
        Self {
            enable_openai: true,
            enable_anthropic: true,
            enable_demo: true,
            enable_priority_scheduling: false,
            routed_dp_size: 1,
            max_top_logprobs: DEFAULT_MAX_TOP_LOGPROBS,
            input_modalities: vec!["text".into()],
            context_length: 32768,
            image_passthrough: false,
            image_limits: ImageLimits::default(),
            model_aliases: Vec::new(),
            context_limit: None,
        }
    }
}

#[derive(Clone)]
struct AppState {
    jobs: mpsc::Sender<GenerationJob>,
    token_counter: Option<TokenCounter>,
    model: Arc<str>,
    next_id: Arc<AtomicU64>,
    routed_dp_size: usize,
    enable_priority_scheduling: bool,
    max_top_logprobs: u32,
    input_modalities: Arc<[String]>,
    context_length: u32,
    image_passthrough: bool,
    image_limits: ImageLimits,
    model_aliases: Arc<[String]>,
    context_limit: Option<ContextLimit>,
    long_slot: Arc<std::sync::atomic::AtomicBool>,
}

/// Request fields echoed by response serializers. The engine owns the prompt.
struct ResponseMetadata {
    id: String,
    model: String,
    reasoning_effort: Option<String>,
    temperature: f64,
    top_p: f64,
    max_output_tokens: Option<usize>,
    logprobs: bool,
    prompt_logprobs: bool,
}

type RequestError = (StatusCode, Json<Value>);
type RequestResult<T> = Result<T, RequestError>;

fn request_error(status: StatusCode, message: impl Into<String>, kind: &str) -> RequestError {
    (status, Json(protocol::json_error(message, kind)))
}

/// Number replies from this server's start time in nanoseconds, so no id repeats one from before a
/// restart or from another card's server. Counting from 1 made clients merge unrelated replies.
fn first_reply_number() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |since| since.as_nanos() as u64)
}

impl AppState {
    /// Passthrough on: fetches and checks every image (400 on any limit); off: nothing to do.
    async fn pass_images(&self, messages: &mut [Value]) -> RequestResult<()> {
        if !self.image_passthrough {
            return Ok(());
        }
        media_passthrough::resolve_images(messages, &self.image_limits)
            .await
            .map_err(openai::invalid_request)
    }

    fn serves_model(&self, model: &str) -> bool {
        model == self.model.as_ref() || self.model_aliases.iter().any(|alias| alias == model)
    }

    fn request_id(&self, prefix: &str) -> String {
        let sequence = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{sequence:016x}")
    }

    /// Context admission (`context_slot`): `Ok(None)` normal, `Ok(Some(guard))` on the long slot.
    async fn admit_context(&self, request: &ConversationRequest, openai: bool) -> Result<Option<context_slot::SlotGuard>, Response> {
        let (Some(limit), Some(counter)) = (self.context_limit.as_ref(), self.token_counter.as_ref()) else {
            return Ok(None);
        };
        let bytes: usize = request.messages.iter().chain(&request.tools).map(|v| v.to_string().len()).sum();
        if context_slot::surely_within(limit, bytes) {
            return Ok(None);
        }
        let (reply, result) = oneshot::channel();
        counter(request.clone(), reply);
        let tokens = match result.await {
            Ok(Ok(tokens)) => tokens,
            Ok(Err(message)) => return Err(openai::invalid_request(message).into_response()),
            Err(_) => return Err(openai::invalid_request("token counting stopped").into_response()),
        };
        context_slot::admit(limit, &self.long_slot, tokens, openai)
    }

    fn enqueue(
        &self,
        request: ConversationRequest,
        error_kind: &str,
    ) -> RequestResult<(ResponseMetadata, mpsc::Receiver<GenerationEvent>)> {
        self.enqueue_with_slot(request, error_kind, None)
    }

    fn enqueue_with_slot(
        &self,
        request: ConversationRequest,
        error_kind: &str,
        context_slot: Option<context_slot::SlotGuard>,
    ) -> RequestResult<(ResponseMetadata, mpsc::Receiver<GenerationEvent>)> {
        let metadata = ResponseMetadata {
            id: request.id.clone(),
            model: request.model.clone(),
            reasoning_effort: request.reasoning_effort.clone(),
            temperature: request.temperature,
            top_p: request.top_p,
            max_output_tokens: request.max_output_tokens,
            logprobs: request.logprobs,
            prompt_logprobs: request.prompt_logprobs,
        };
        let (events, receiver) = mpsc::channel(EVENT_QUEUE_CAPACITY);
        match self.jobs.try_send(GenerationJob {
            request,
            events,
            enqueued_at: Instant::now(),
            context_slot,
        }) {
            Ok(()) => Ok((metadata, receiver)),
            Err(mpsc::error::TrySendError::Full(_)) => Err(request_error(
                StatusCode::TOO_MANY_REQUESTS,
                "the inference request queue is full; retry later",
                error_kind,
            )),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(request_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "the inference engine is not running",
                error_kind,
            )),
        }
    }
}

pub fn router(
    model: impl Into<Arc<str>>,
    jobs: mpsc::Sender<GenerationJob>,
    token_counter: Option<TokenCounter>,
    routes: RouteConfig,
    metrics: Option<MetricsEndpoint>,
) -> Router {
    let state = AppState {
        jobs,
        token_counter,
        model: model.into(),
        next_id: Arc::new(AtomicU64::new(first_reply_number())),
        routed_dp_size: routes.routed_dp_size,
        enable_priority_scheduling: routes.enable_priority_scheduling,
        max_top_logprobs: routes.max_top_logprobs,
        input_modalities: routes.input_modalities.into(),
        context_length: routes.context_length,
        image_passthrough: routes.image_passthrough,
        image_limits: routes.image_limits,
        model_aliases: routes.model_aliases.into(),
        context_limit: routes.context_limit,
        long_slot: Arc::new(std::sync::atomic::AtomicBool::new(false)),
    };
    let mut router = Router::new().route("/health", get(openai::health));
    if let Some(metrics) = metrics {
        router = router.route(
            "/metrics",
            get(move |headers: HeaderMap| {
                let metrics = metrics.clone();
                async move { metrics.response(&headers) }
            }),
        );
    }
    if routes.enable_demo {
        router = router.route("/", get(openai::index));
    }
    if routes.enable_openai {
        router = router
            .route("/v1/models", get(openai::models))
            .route("/v1/chat/completions", post(openai::chat_completions))
            .route("/v1/responses", post(openai::responses))
            .route("/v1/responses/input_tokens", post(openai::input_tokens));
    }
    if routes.enable_anthropic {
        router = router
            .route("/v1/messages", post(anthropic::messages))
            .route("/v1/messages/count_tokens", post(anthropic::count_tokens));
    }
    router
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state)
}

fn low_latency_listener(
    listener: tokio::net::TcpListener,
) -> impl axum::serve::Listener<Io = tokio::net::TcpStream, Addr = std::net::SocketAddr> {
    listener.tap_io(|stream| {
        if let Err(error) = stream.set_nodelay(true) {
            eprintln!("failed to enable TCP_NODELAY on HTTP connection: {error}");
        }
    })
}

#[cfg(test)]
#[tokio::test]
async fn accepted_http_socket_has_nodelay() {
    use axum::serve::Listener;
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = socket.local_addr().unwrap();
    let mut listener = low_latency_listener(socket);
    let _client = tokio::net::TcpStream::connect(addr).await.unwrap();
    let (stream, _) = listener.accept().await;
    assert!(stream.nodelay().unwrap());
}

/// Stop accepting connections when requested and bound the time spent draining
/// existing HTTP connections. The hosting runtime may then be dropped even if
/// a client has stopped reading its response.
pub async fn serve_router_with_shutdown(
    listener: tokio::net::TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()>,
) -> std::io::Result<()> {
    let (stop, stopped) = oneshot::channel::<()>();
    let server = axum::serve(low_latency_listener(listener), app)
        .with_graceful_shutdown(async {
            let _ = stopped.await;
        })
        .into_future();
    tokio::pin!(server);
    tokio::select! {
        result = &mut server => result,
        () = shutdown => {
            let _ = stop.send(());
            tokio::time::timeout(Duration::from_secs(5), &mut server)
                .await
                .unwrap_or(Ok(()))
        }
    }
}
