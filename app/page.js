"use client";
import { useEffect, useRef, useState } from "react";

// Bundled model and weights: no network dependency at prediction time.
// Versioned asset names prevent stale CDN weights from being paired with a newer manifest.
const MODEL_URL = "/models/mnist-model-v2.json";
export default function Home() {
  const canvas = useRef(null), model = useRef(null), drawing = useRef(false);
  const [ready,setReady] = useState(false), [result,setResult] = useState(null), [message,setMessage] = useState("Loading MNIST model…");
  useEffect(() => { let active=true; import("@tensorflow/tfjs").then(async tf=>{ model.current=await tf.loadGraphModel(MODEL_URL); if(active){setReady(true);setMessage("Model ready — draw a digit.");} }).catch(error=>{console.error(error);setMessage("Could not load the model. Check your internet connection and refresh.");}); return()=>active=false; },[]);
  // CSS does not change canvas pixels. Paint a real white background so drawing
  // and the MNIST inversion step always see the same image.
  useEffect(() => { clear(); }, []);
  const point = e => { const c=canvas.current,r=c.getBoundingClientRect(); return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]; };
  const start=e=>{ drawing.current=true; const [x,y]=point(e),ctx=canvas.current.getContext("2d"); ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.1,y+.1);ctx.strokeStyle="#111827";ctx.lineWidth=22;ctx.lineCap="round";ctx.stroke(); };
  const move=e=>{ if(!drawing.current)return; const [x,y]=point(e),ctx=canvas.current.getContext("2d");ctx.lineTo(x,y);ctx.strokeStyle="#111827";ctx.lineWidth=22;ctx.lineCap="round";ctx.stroke(); };
  const clear=()=>{ const c=canvas.current;if(!c)return;const ctx=c.getContext("2d");ctx.fillStyle="#ffffff";ctx.fillRect(0,0,c.width,c.height);setResult(null); };
  const prepare=()=>{ const source=canvas.current,ctx=source.getContext("2d"),pixels=ctx.getImageData(0,0,source.width,source.height).data;let left=source.width,top=source.height,right=-1,bottom=-1;for(let y=0;y<source.height;y++)for(let x=0;x<source.width;x++){const i=(y*source.width+x)*4;if(pixels[i]<220){left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,y);bottom=Math.max(bottom,y);}}if(right<0)return null;const crop=document.createElement("canvas"),cw=right-left+1,ch=bottom-top+1;crop.width=cw;crop.height=ch;crop.getContext("2d").drawImage(source,left,top,cw,ch,0,0,cw,ch);const normalized=document.createElement("canvas");normalized.width=28;normalized.height=28;const nctx=normalized.getContext("2d");
    // MNIST is white ink on a black field after inversion. Keep the source
    // background white here; a black fill would become a false white border.
    nctx.fillStyle="#fff";nctx.fillRect(0,0,28,28);
    const scale=Math.min(20/cw,20/ch),w=Math.max(1,Math.round(cw*scale)),h=Math.max(1,Math.round(ch*scale));
    nctx.drawImage(crop,0,0,cw,ch,Math.round((28-w)/2),Math.round((28-h)/2),w,h);
    // Match MNIST placement: align the ink's center of mass, not merely the
    // bounding rectangle. This matters most for slanted 2s and 7s.
    const image=nctx.getImageData(0,0,28,28);let mass=0,mx=0,my=0;
    for(let y=0;y<28;y++)for(let x=0;x<28;x++){const weight=255-image.data[(y*28+x)*4];mass+=weight;mx+=x*weight;my+=y*weight;}
    if(mass){const dx=Math.round(14-mx/mass),dy=Math.round(14-my/mass);if(dx||dy){nctx.fillStyle="#fff";nctx.fillRect(0,0,28,28);nctx.putImageData(image,dx,dy);}}
    return normalized; };
  const predict=async()=>{ if(!model.current)return;const normalized=prepare();if(!normalized){setMessage("Draw one clear digit before recognizing it.");return;}const tf=await import("@tensorflow/tfjs");const input=tf.tidy(()=>tf.browser.fromPixels(normalized,1).toFloat().div(255).mul(-1).add(1).reshape([1,784]));const output=model.current.execute(input,"out/Softmax");const p=Array.from(await output.data());input.dispose();output.dispose();const order=p.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]);const entropy=-p.reduce((s,v)=>s+v*Math.log(v+1e-10),0)/Math.log(10);setResult({top:order.slice(0,3),entropy,review:order[0][1]<.75||entropy>.55}); };
  return <main><p className="eyebrow">Browser ML · No image upload</p><h1>✦ Digit Aurora</h1><p className="muted">A handwritten-digit recognizer with a Confidence Compass. Your drawing stays in this browser.</p><section className="grid"><div className="panel"><canvas ref={canvas} width="280" height="280" onPointerDown={start} onPointerMove={move} onPointerUp={()=>drawing.current=false} onPointerLeave={()=>drawing.current=false}/><div className="controls"><button onClick={predict} disabled={!ready}>Recognize</button><button className="secondary" onClick={clear}>Clear</button></div></div><div className="panel"><p className="muted">{message}</p>{result ? <><div className="digit">{result.top[0][0]}</div><b>{(result.top[0][1]*100).toFixed(1)}% confidence</b><p>{result.review?"Take a second look: this prediction is uncertain.":"Confidence Compass: strong match."}</p><div className="bars">{result.top.map(([d,p])=><div key={d}><span>{d} · {(p*100).toFixed(1)}%</span><div className="bar"><i style={{width:`${p*100}%`}}/></div></div>)}</div><p className="muted">Uncertainty: {(result.entropy*100).toFixed(1)}%</p></>:<p>Draw a single digit, then select <b>Recognize</b>.</p>}</div></section></main>;
}
