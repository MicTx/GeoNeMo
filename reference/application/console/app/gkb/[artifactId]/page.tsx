// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { GkbArtifactWorkspace } from "@/components/gkb/GkbArtifactWorkspace";
export default async function GkbArtifactPage({params}:{params:Promise<{artifactId:string}>}){const{artifactId}=await params;return <GkbArtifactWorkspace artifactId={artifactId}/>}
