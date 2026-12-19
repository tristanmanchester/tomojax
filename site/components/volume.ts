// microstructure_volumes.py stores two (z, y, x) arrays. Solid is 128 in both.
export const side = 192;
const voxels = side ** 3;
const vertex = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.);
  gl_Position = vec4(p, 0., 1.);
}`;

export async function loadVolume(name: string, signal: AbortSignal) {
  const [file, shader] = await Promise.all(
    [`${name}.bin`, "volume.glsl"].map((path) =>
      fetch(`/microstructures/${path}`, { signal }),
    ),
  );
  if (!file.ok || !shader.ok || !file.body) throw Error("Volume unavailable");
  const stream = file.body.pipeThrough(new DecompressionStream("gzip"));
  const data = new Uint8Array(await new Response(stream).arrayBuffer());
  if (data.length !== 2 * voxels) throw Error("Incomplete volume");
  return { data, source: await shader.text() };
}

export function renderer(
  canvas: HTMLCanvasElement,
  source: string,
  data: Uint8Array,
) {
  const gl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
  });
  if (!gl) throw Error("WebGL 2 unavailable");
  const program = gl.createProgram();
  function attach(type: number, code: string) {
    const shader = gl?.createShader(type);
    if (!shader || !gl) throw Error("Shader unavailable");
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  attach(gl.VERTEX_SHADER, vertex);
  attach(
    gl.FRAGMENT_SHADER,
    `#version 300 es
precision highp float;
precision highp sampler3D;
${source}`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw Error(message ?? "Cannot link renderer");
  }
  // biome-ignore lint/correctness/useHookAtTopLevel: WebGL method, not a React hook.
  gl.useProgram(program);
  const texture = gl.createTexture();
  const target = gl.TEXTURE_3D;
  gl.bindTexture(target, texture);
  gl.texImage3D(
    target,
    0,
    gl.R8,
    side,
    side,
    side,
    0,
    gl.RED,
    gl.UNSIGNED_BYTE,
    data.subarray(0, voxels),
  );
  for (const axis of [
    gl.TEXTURE_WRAP_S,
    gl.TEXTURE_WRAP_T,
    gl.TEXTURE_WRAP_R,
  ]) {
    gl.texParameteri(target, axis, gl.CLAMP_TO_EDGE);
  }
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.generateMipmap(target);
  const location = (name: string) => gl.getUniformLocation(program, name);
  return {
    draw(
      yaw: number,
      pitch: number,
      zoom: number,
      layer: number,
      mode: number,
      pigment: number[],
      gain: number,
      moving: boolean,
    ) {
      // Render a smaller preview while dragging. Supersample once the pointer stops.
      const scale = mode === 0 ? 2 : window.devicePixelRatio;
      const pixels = Math.min(
        moving ? 240 : mode === 0 ? 1024 : 640,
        Math.ceil(canvas.clientWidth * scale),
      );
      if (canvas.width !== pixels) canvas.width = canvas.height = pixels;
      gl.viewport(0, 0, pixels, pixels);
      gl.uniform2f(location("size"), pixels, pixels);
      gl.uniform2f(
        location("angle"),
        (yaw * Math.PI) / 180,
        (pitch * Math.PI) / 180,
      );
      gl.uniform1f(location("zoom"), zoom);
      gl.uniform1f(location("layer"), layer === side - 1 ? side : layer + 0.5);
      gl.uniform1i(location("mode"), mode);
      gl.uniform3fv(location("pigment"), pigment);
      gl.uniform1f(location("gain"), gain);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    dispose() {
      gl.deleteTexture(texture);
      gl.deleteProgram(program);
    },
  };
}

export function section(
  canvas: HTMLCanvasElement,
  data: Uint8Array,
  z: number,
  kind: "fit" | "truth" | "error",
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const image = ctx.createImageData(side, side);
  for (let i = 0; i < side * side; i++) {
    const src = z * side * side + i;
    // z slices use an origin at the lower left, just like the figures in the guide.
    const dest = 4 * ((side - 1 - Math.floor(i / side)) * side + (i % side));
    const delta = data[src] - data[src + voxels];
    const value = data[src + (kind === "truth" ? voxels : 0)] / 128;
    const error = Math.sqrt(Math.min(1, Math.abs(delta) / 32));
    const rgb = image.data;
    rgb[dest] = kind === "error" ? error * (delta > 0 ? 255 : 39) : value * 255;
    rgb[dest + 1] =
      kind === "error" ? error * (delta > 0 ? 151 : 200) : value * 255;
    rgb[dest + 2] =
      kind === "error" ? error * (delta > 0 ? 64 : 255) : value * 255;
    rgb[dest + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}
