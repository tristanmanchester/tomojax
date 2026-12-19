"use client";

import { Minus, Orbit, Plus, RotateCcw, X } from "lucide-react";
import Image from "next/image";
import { useEffect, useRef, useState } from "react";
import poster from "@/public/images/microstructure-atlas.webp";
import { loadVolume, renderer, section, side } from "./volume";

const samples = [
  {
    id: "gyroid",
    name: "Gyroid",
    color: [0.056, 0.54, 0.53],
    yaw: -37,
    pitch: 24,
    z: 150,
    zoom: 1.1,
    mode: 0,
  },
  {
    id: "tree",
    name: "Branches",
    color: [1, 0.32, 0.1],
    yaw: 8,
    pitch: 8,
    z: 161,
    zoom: 1.28,
    mode: 2,
  },
  {
    id: "foam",
    name: "Foam",
    color: [0.99, 0.48, 0.12],
    yaw: -54,
    pitch: 25,
    z: 191,
    zoom: 1.04,
    mode: 0,
  },
  {
    id: "fibers",
    name: "Fibers",
    color: [0.35, 0.27, 1],
    yaw: -59,
    pitch: 28,
    z: 191,
    zoom: 1.06,
    mode: 0,
  },
];
const modes = ["Surface", "X-ray", "Depth"];
const tab =
  "grow rounded-md px-2 py-2 hover:bg-white/10 aria-pressed:bg-[#d6f1e7] aria-pressed:text-[#102620] focus-visible:outline-2";
const icon = "p-2 rounded-md hover:bg-white/15 disabled:opacity-40";
type Sample = (typeof samples)[number];

export function Microstructures() {
  const [active, setActive] = useState(false);
  const [failed, setFailed] = useState(false);
  const [sample, setSample] = useState(samples[0]);
  return (
    <span className="not-prose my-5 block overflow-hidden rounded-xl bg-[#070b11] text-sm text-slate-100 shadow-(--tj-figure-shadow)">
      {active && !failed ? (
        <>
          <span className="flex items-center gap-1 border-b border-white/10 p-2 max-sm:text-xs">
            {samples.map((s) => (
              <button
                key={s.id}
                type="button"
                className={tab}
                aria-pressed={sample === s}
                onClick={() => setSample(s)}
              >
                {s.name}
              </button>
            ))}
            <button
              type="button"
              aria-label="Close 3D view"
              className={icon}
              onClick={() => setActive(false)}
            >
              <X size={16} />
            </button>
          </span>
          <Explorer sample={sample} onError={setFailed} />
        </>
      ) : (
        <span className="relative block">
          <Image
            className="block h-auto w-full"
            src={poster}
            alt="TomoJAX reconstructions of a cut gyroid, a branching network, open foam and curved fibers."
          />
          {failed ? (
            <span role="status" className="block p-3">
              The interactive view needs WebGL 2 and the volume files. Showing
              the static renderings.
            </span>
          ) : (
            <button
              type="button"
              onClick={() => setActive(true)}
              className="absolute left-1/2 top-1/2 flex -translate-x-1/2 -translate-y-1/2 items-center gap-2 whitespace-nowrap rounded-full border border-white/40 bg-[#f0fff9] px-5 py-3 font-semibold text-[#10251f] shadow-xl hover:bg-white"
            >
              <Orbit size={18} /> Explore in 3D
            </button>
          )}
        </span>
      )}
    </span>
  );
}

function Explorer({
  sample,
  onError,
}: {
  sample: Sample;
  onError: (failed: boolean) => void;
}) {
  const main = useRef<HTMLCanvasElement>(null);
  const slice = useRef<HTMLCanvasElement>(null);
  const error = useRef<HTMLCanvasElement>(null);
  const [view, setView] = useState(sample);
  const [reference, setReference] = useState(false);
  const [moving, setMoving] = useState(false);
  const [volume, setVolume] = useState<{
    data: Uint8Array;
    gpu: ReturnType<typeof renderer>;
    id: string;
  }>();
  const loading = volume?.id !== sample.id;
  const { mode, yaw, pitch, z, zoom } = view;
  useEffect(() => {
    const canvas = main.current;
    if (!canvas) return;
    const controller = new AbortController();
    const { signal } = controller;
    let gpu: ReturnType<typeof renderer> | undefined;
    setVolume(undefined);
    setView(sample);
    const lose = () => onError(true);
    canvas.addEventListener("webglcontextlost", lose);
    loadVolume(sample.id, signal)
      .then(({ data, source }) => {
        if (signal.aborted) return;
        gpu = renderer(canvas, source, data);
        setVolume({ data, gpu, id: sample.id });
      })
      .catch(() => {
        if (!signal.aborted) onError(true);
      });
    return () => {
      controller.abort();
      canvas.removeEventListener("webglcontextlost", lose);
      gpu?.dispose();
    };
  }, [sample, onError]);
  useEffect(() => {
    if (!volume || loading || !slice.current || !error.current) return;
    section(slice.current, volume.data, z, reference ? "truth" : "fit");
    section(error.current, volume.data, z, "error");
  }, [reference, z, volume, loading]);
  useEffect(() => {
    if (!volume || loading || !main.current) return;
    let id = 0;
    function refresh() {
      cancelAnimationFrame(id);
      id = requestAnimationFrame(() =>
        volume?.gpu.draw(
          yaw,
          pitch,
          zoom,
          z,
          mode,
          sample.color,
          sample.id === "tree" ? 0.04 : 0.024,
          moving,
        ),
      );
    }
    const observer = new ResizeObserver(refresh);
    observer.observe(main.current);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(id);
    };
  }, [volume, loading, sample, yaw, pitch, zoom, z, mode, moving]);
  function rotate(dx: number, dy: number) {
    setView((v) => ({
      ...v,
      yaw: v.yaw - dx,
      pitch: Math.max(-89, Math.min(89, v.pitch + dy)),
    }));
  }
  const pointer = useRef({ x: 0, y: 0 });
  return (
    <>
      <span className="relative grid items-center sm:grid-cols-[2.4fr_1fr]">
        <canvas
          ref={main}
          aria-label="Rotate the volume with the arrow keys or by dragging"
          tabIndex={0}
          className="aspect-square w-full cursor-grab touch-none active:cursor-grabbing focus-visible:outline-2 focus-visible:-outline-offset-2"
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            pointer.current = { x: e.clientX, y: e.clientY };
            setMoving(true);
          }}
          onPointerMove={(e) => {
            if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
            const scale = 200 / e.currentTarget.clientWidth;
            rotate(
              (e.clientX - pointer.current.x) * scale,
              (e.clientY - pointer.current.y) * scale,
            );
            pointer.current = { x: e.clientX, y: e.clientY };
          }}
          onLostPointerCapture={() => setMoving(false)}
          onKeyDown={(e) => {
            if (
              !["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(
                e.key,
              )
            )
              return;
            e.preventDefault();
            rotate(
              e.key === "ArrowLeft" ? 6 : e.key === "ArrowRight" ? -6 : 0,
              e.key === "ArrowUp" ? 6 : e.key === "ArrowDown" ? -6 : 0,
            );
          }}
        />
        <span className="grid gap-3 p-3 text-xs max-sm:grid-cols-2 sm:pl-0">
          <span>
            <button
              type="button"
              aria-pressed={reference}
              className="mb-1 flex w-full items-center justify-between gap-1 text-slate-200 hover:text-white"
              onClick={() => setReference(!reference)}
            >
              {reference ? "Reference" : "FISTA-TV"}
              <span className="text-[11px] text-teal-200 underline underline-offset-2">
                Swap
              </span>
            </button>
            <canvas
              ref={slice}
              width={side}
              height={side}
              className="w-full rounded-md border border-white/15"
              aria-label="Axial attenuation slice"
            />
          </span>
          <span>
            <span className="mb-1 flex flex-wrap justify-between">
              <span className="text-[#40d2ff]">− Under</span>
              <span className="text-[#ffab59]">+ Over</span>
            </span>
            <canvas
              ref={error}
              width={side}
              height={side}
              className="w-full rounded-md border border-white/15"
              aria-label="Reconstructed attenuation minus the phantom at this slice"
            />
          </span>
        </span>
        {loading && (
          <span
            role="status"
            className="absolute inset-0 grid place-items-center bg-[#070b11]"
          >
            Loading {sample.name}…
          </span>
        )}
      </span>
      <span className="flex items-center gap-3 border-t border-white/10 px-4 py-3 text-xs">
        <label htmlFor="cut-height">Slice</label>
        <input
          id="cut-height"
          type="range"
          min={0}
          max={side - 1}
          value={z}
          onChange={(e) => setView({ ...view, z: e.target.valueAsNumber })}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            setMoving(true);
          }}
          onLostPointerCapture={() => setMoving(false)}
          onPointerUp={() => setMoving(false)}
          className="min-w-0 flex-1 accent-[#ffcc73]"
        />
        <span className="w-16 text-right tabular-nums">
          {z} / {side - 1}
        </span>
      </span>
      <span className="flex flex-wrap items-center gap-1 px-2 pb-2 max-sm:text-xs">
        {modes.map((label, i) => (
          <button
            key={label}
            type="button"
            className={tab}
            aria-pressed={mode === i}
            onClick={() => setView({ ...view, mode: i })}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          className={icon}
          aria-label="Zoom out"
          disabled={zoom <= 0.8}
          onClick={() => setView({ ...view, zoom: Math.max(0.8, zoom / 1.2) })}
        >
          <Minus size={16} />
        </button>
        <button
          type="button"
          className={icon}
          aria-label="Zoom in"
          disabled={zoom >= 3}
          onClick={() => setView({ ...view, zoom: Math.min(3, zoom * 1.2) })}
        >
          <Plus size={16} />
        </button>
        <button
          type="button"
          className={icon}
          aria-label="Reset view"
          onClick={() => {
            setView(sample);
            setReference(false);
          }}
        >
          <RotateCcw size={16} />
        </button>
      </span>
      <span className="block px-4 pb-3 text-xs text-slate-300">
        {
          [
            z === side - 1
              ? "Drag to rotate. Move the slice slider to cut into the volume."
              : "Drag to rotate. Gold marks the cut through the reconstructed surface.",
            "Brighter rays pass through more material. This projection uses the visible volume.",
            "Near structures glow orange. Blue and violet structures lie farther away.",
          ][mode]
        }
      </span>
    </>
  );
}
