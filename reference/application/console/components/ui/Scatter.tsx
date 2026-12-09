// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import * as React from "react";
import { cn } from "@/lib/utils";

export interface ScatterDatum { id:string; x:number; y:number; label?:string }
interface ScatterProps { points:ScatterDatum[]; selectedId?:string|null; onSelect?:(id:string)=>void; size?:number; className?:string }

/** Dependency-free SVG scatter plot retained from the Playground UI. */
export function Scatter({points,selectedId,onSelect,size=520,className}:ScatterProps){
  const { t } = useLocale();
  const pad=24; const span=size-2*pad;
  const {xs,ys}=React.useMemo(()=>({xs:points.map(point=>point.x),ys:points.map(point=>point.y)}),[points]);
  const norm=(value:number,values:number[])=>{if(!values.length)return .5;const low=Math.min(...values);const high=Math.max(...values);return high-low<1e-12?.5:(value-low)/(high-low)};
  if(!points.length)return <div className={cn("flex items-center justify-center rounded-lg border border-border text-sm text-muted-foreground",className)} style={{height:size}}>{t("No vectors to plot.")}</div>;
  return <svg viewBox={`0 0 ${size} ${size}`} className={cn("rounded-lg border border-border bg-card",className)} style={{width:"100%",maxWidth:size}} role="img" aria-label={t("Embedding scatter plot")}>{points.map(point=>{const selected=point.id===selectedId;return <circle key={point.id} cx={pad+norm(point.x,xs)*span} cy={pad+(1-norm(point.y,ys))*span} r={selected?7:4} className={cn("cursor-pointer transition-all",selected?"fill-red-400 stroke-red-100":"fill-blue-400 stroke-blue-200")} strokeWidth={selected?2:1} onClick={()=>onSelect?.(point.id)}>{point.label&&<title>{point.label}</title>}</circle>})}</svg>;
}
