"use client";

import { Pause, Play } from "lucide-react";
import Image from "next/image";
import { type RefObject, useEffect, useRef, useState } from "react";

const palettes = {
  Coral: "#62e9ec, #ff596a 70%",
  Frost: "#2676dd, #83fffe",
  Inferno: "#8539c0, #fa4587, #ffcb4b",
  Magenta: "#4277e3, #ff66db",
  Lagoon: "#0098ac, #94ff81",
};
const fps = 60;
const frames = 720;
const startMinutes = 10 * 60 + 10;

export function WatchScan() {
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [palette, setPalette] = useState("Coral");

  useEffect(() => {
    const player = video.current;
    if (!player) return;
    let resume = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const visibility = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && !player.paused) {
        player.pause();
        resume = true;
      } else if (entry.isIntersecting && resume) {
        resume = false;
        // A browser can block autoplay. The poster and play button remain available.
        player.play().catch(() => {});
      }
    });
    visibility.observe(player);
    return () => visibility.disconnect();
  }, []);

  return (
    <span id="calibre-115" className="not-prose my-5 block scroll-mt-20">
      <span className="grid grid-cols-[40%_60%] overflow-hidden rounded-lg bg-[#090e17] shadow-(--tj-figure-shadow)">
        <video
          ref={video}
          aria-label="Simulated 120 keV X-ray of Calibre 11.5 advancing 12 hours during one full turn in 12 seconds"
          className="h-auto w-full"
          width={640}
          height={900}
          muted
          playsInline
          loop
          preload="metadata"
          src="/calibre-115/scan.mp4"
          poster="/calibre-115/front.webp"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
        />
        <Image
          alt={`Bare watch movement reconstructed from 600 views on 38.5 µm voxels, shown with the ${palette} attenuation scale`}
          className="h-auto w-full"
          width={1152}
          height={1080}
          src={`/calibre-115/${palette.toLowerCase()}.webp`}
          loading="eager"
        />
      </span>
      <span className="mt-2 flex flex-wrap items-center gap-2 text-xs">
        <span className="flex min-w-40 flex-1 items-center gap-2">
          <button
            type="button"
            className="rounded-md border p-2 hover:bg-fd-accent"
            aria-label={playing ? "Pause rotation" : "Play rotation"}
            onClick={() => {
              const player = video.current;
              if (player?.paused) void player.play();
              else player?.pause();
            }}
          >
            {playing ? <Pause size={15} /> : <Play size={15} />}
          </button>
          <RotationAngle video={video} playing={playing} />
        </span>
        <span className="flex grow flex-wrap justify-between gap-0.5">
          {Object.entries(palettes).map(([name, colors]) => (
            <button
              type="button"
              key={name}
              aria-pressed={palette === name}
              onClick={() => setPalette(name)}
              className="flex grow items-center justify-center gap-1 rounded-md border border-transparent px-1 py-2 hover:bg-fd-accent aria-pressed:border-fd-border aria-pressed:bg-fd-secondary max-sm:flex-col"
            >
              <span
                className="size-3 rounded-full max-sm:h-1.5 max-sm:w-5"
                style={{ background: `linear-gradient(130deg, ${colors})` }}
              />
              {name}
            </button>
          ))}
        </span>
      </span>
    </span>
  );
}

// Keep frame updates local to the slider and its angle readout.
function RotationAngle({
  video,
  playing,
}: {
  video: RefObject<HTMLVideoElement | null>;
  playing: boolean;
}) {
  const [frame, setFrame] = useState(0);
  useEffect(() => {
    const player = video.current;
    if (!player || !playing) return;
    const update = () => {
      setFrame(Math.min(frames - 1, Math.floor(player.currentTime * fps)));
      id = requestAnimationFrame(update);
    };
    let id = requestAnimationFrame(update);
    return () => cancelAnimationFrame(id);
  }, [video, playing]);

  // The watch advances one minute per frame, starting at 10:10.
  const minutes = startMinutes + frame;
  const time = `${Math.floor(minutes / 60) % 12 || 12}:${String(minutes % 60).padStart(2, "0")}`;
  return (
    <>
      <input
        aria-label="Rotation angle"
        aria-valuetext={`${frame / 2} degrees, watch time ${time}`}
        className="min-w-0 flex-1 accent-fd-primary"
        type="range"
        min={0}
        max={frames - 1}
        value={frame}
        onChange={(event) => {
          const player = video.current;
          if (!player) return;
          player.pause();
          const next = event.currentTarget.valueAsNumber;
          player.currentTime = next / fps;
          setFrame(next);
        }}
      />
      <span className="w-12 text-right tabular-nums">
        {(frame / 2).toFixed(1)}°
      </span>
    </>
  );
}
