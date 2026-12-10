# Commercial Dual-License Agreement Summary

Copyright (c) 2026 LiquidLava1990 / Banz F1 Project Contributors. All rights reserved.

## Dual-Licensing Model

This software (`banz-gaudi-compiler` and `banz-f1-engine`, collectively the "Banz F1 Software") is distributed under a dual-licensing model:

1. **Open-Source License (GNU AGPLv3):**
   Open-source use, modification, and redistribution are governed by the **GNU Affero General Public License, Version 3 or later (`AGPL-3.0-or-later`)**. See the full verbatim license text in [LICENSE](./LICENSE).
   Under AGPL-3.0 Section 13, if you modify the Banz F1 Software and allow users to interact with it remotely over a computer network (including hosted inference APIs, SaaS endpoints, cloud serving platforms, or internal-to-customer API gateways), you must offer the Corresponding Source of your modified version to all such users under the terms of AGPL-3.0.

2. **Commercial License:**
   Organizations, cloud providers, hardware vendors, and commercial enterprises that wish to:
   - Run modified versions of the Banz F1 Software as a closed-source hosted API, SaaS platform, or managed inference service without AGPL-3.0 network source-disclosure obligations;
   - Integrate, statically/dynamically link, or embed the compiler, TPC-C kernels, runners, or control-plane server into proprietary commercial software or appliances;
   - Obtain enterprise support, custom model onboarding, or custom Gaudi 2 / Gaudi 3 kernel engineering;

   may obtain a **Commercial License** directly from the copyright holder (`LiquidLava1990` / Banz F1 Project).

## Commercial License Scope & Standard Terms

A commercial license agreement typically grants a non-exclusive, worldwide license (per-node, per-cluster, or enterprise-wide) to use, modify, compile, deploy, and distribute derivative works in closed-source commercial products and hosted services without AGPL-3.0 copyleft or network source-disclosure obligations.

- **Contact for Commercial Licensing:** Open a licensing inquiry via GitHub (`https://github.com/LiquidLava1990`) or contact the copyright holder through the official repository security/licensing contact listed on the `LiquidLava1990` GitHub profile.
- **No Retroactive Grant Without Agreement:** Absent a signed written Commercial License agreement executed by the copyright holder, all use of this repository is strictly governed by `AGPL-3.0-or-later`.

## Third-Party Permissive Components

Portions of this repository incorporate or derive from permissive third-party open-source components licensed under the **Apache License 2.0**, **MIT License**, or compatible open licenses (including GaudiRT TPC-C kernel derivatives and Resin Rust HTTP/scheduler crates where included). Those third-party components remain subject to their original permissive licenses and copyright notices as documented in [NOTICE](./NOTICE). Commercial licensing of the Banz F1 Software covers the original Banz F1 copyrightable works and modifications; all upstream Apache-2.0 and MIT attribution requirements in `NOTICE` continue to apply.

## Patent, Trademark, and Warranty Notice

- **Patents:** Under the open-source `AGPL-3.0-or-later` license, patent rights are governed by AGPL-3.0 Section 11. Commercial license agreements specify explicit patent grants for licensed deployments.
- **Trademarks:** "Banz F1", "banz-gaudi-compiler", and "banz-f1-engine" identify this project. Neither the AGPL-3.0 license nor this summary grants permission to use project names or trademarks for endorsement without written consent. Intel, Habana, and Gaudi are trademarks of Intel Corporation or its subsidiaries; their mention identifies compatible hardware and external runtime libraries only and implies no affiliation, sponsorship, or endorsement.
- **Disclaimer of Warranty:** Unless explicitly agreed in a signed Commercial License and Support Agreement, this software is provided "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT.
