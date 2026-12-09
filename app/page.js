"use client";
import { useEffect, useRef, useState } from "react";

// Official TensorFlow.js MNIST classifier (model + weights are CORS-enabled).
const MODEL_URL = "https://storage.googleapis.com/tfjs-models/tfjs/mnist_v1/model.json";
export default function Home() {
  const canvas = useRef(null), model = useRef(null), drawing = useRef(false);
  const [ready,setReady] = useState(false), [result,setResult] = useState(null), [message,setMessage] = useState("Loading MNIST model…");
  useEffect(() => { let active=true; import("@tensorflow/tfjs").then(async tf=>{ model.current=await tf.loadLayersModel(MODEL_URL); if(active){setReady(true);setMessage("Model ready — draw a digit.");} }).catch(()=>setMessage("Could not load the model. Check your internet connection and refresh.")); return()=>active=false; },[]);
  const point = e => { const c=canvas.current,r=c.getBoundingClientRect(); return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]; };
  const start=e=>{ drawing.current=true; const [x,y]=point(e),ctx=canvas.current.getContext("2d"); ctx.beginPath();ctx.moveTo(x,y); };
  const move=e=>{ if(!drawing.current)return; const [x,y]=point(e),ctx=canvas.current.getContext("2d");ctx.lineTo(x,y);ctx.strokeStyle="#111827";ctx.lineWidth=22;ctx.lineCap="round";ctx.stroke(); };
  const clear=()=>{ const c=canvas.current;c.getContext("2d").clearRect(0,0,c.width,c.height);setResult(null); };
  const predict=async()=>{ if(!model.current)return; const tf=await import("@tensorflow/tfjs"); const c=canvas.current; const input=tf.tidy(()=>tf.browser.fromPixels(c,1).resizeBilinear([28,28]).toFloat().div(255).mul(-1).add(1).reshape([1,28,28,1])); const p=Array.from(await model.current.predict(input).data()); input.dispose(); const order=p.map((v,i)=>[i,v]).sort((a,b)=>b[1]-a[1]); const entropy=-p.reduce((s,v)=>s+v*Math.log(v+1e-10),0)/Math.log(10); setResult({top:order.slice(0,3),entropy,review:order[0][1]<.75||entropy>.55}); };
  return <main><p className="eyebrow">Browser ML · No image upload</p><h1>✦ Digit Aurora</h1><p className="muted">A handwritten-digit recognizer with a Confidence Compass. Your drawing stays in this browser.</p><section className="grid"><div className="panel"><canvas ref={canvas} width="280" height="280" onPointerDown={start} onPointerMove={move} onPointerUp={()=>drawing.current=false} onPointerLeave={()=>drawing.current=false}/><div className="controls"><button onClick={predict} disabled={!ready}>Recognize</button><button className="secondary" onClick={clear}>Clear</button></div></div><div className="panel"><p className="muted">{message}</p>{result ? <><div className="digit">{result.top[0][0]}</div><b>{(result.top[0][1]*100).toFixed(1)}% confidence</b><p>{result.review?"Take a second look: this prediction is uncertain.":"Confidence Compass: strong match."}</p><div className="bars">{result.top.map(([d,p])=><div key={d}><span>{d} · {(p*100).toFixed(1)}%</span><div className="bar"><i style={{width:`${p*100}%`}}/></div></div>)}</div><p className="muted">Uncertainty: {(result.entropy*100).toFixed(1)}%</p></>:<p>Draw a single digit, then select <b>Recognize</b>.</p>}</div></section></main>;
}

