import { createServer } from "node:http";
import { Readable } from "node:stream";
import { demosJson, modelsJson, predictionJson } from "./fixtures.ts";
import { syntheticPng } from "./png.ts";

const port = Number(process.env.MOCK_API_PORT ?? 8787);
const dataUrl = (png: Buffer) => `data:image/png;base64,${png.toString("base64")}`;

function seedOf(sampleId: string): number {
  return [...sampleId].reduce((sum, ch) => sum + ch.charCodeAt(0), 0);
}

function prediction(modelId: string, truth: string | null, seed: number) {
  const model = modelsJson.find((m) => m.id === modelId);
  const volumetric = model?.input.dims === 3;
  const image = (size: number, heat: boolean, offset = 0) =>
    dataUrl(syntheticPng({ size, seed: seed + offset, heat }));
  const depths = [...Array(volumetric ? 48 : 0).keys()];
  const base = {
    model: modelId,
    task: model?.task,
    slices: volumetric
      ? {
          input: depths.map((d) => image(128, false, d)),
          overlay: depths.map((d) => image(128, true, d)),
        }
      : null,
  };
  if (model?.task === "detection") {
    const box = { label: model.classes[0], score: 0.81, x1: 60, y1: 70, x2: 120, y2: 130 };
    return predictionJson({
      truth,
      ...base,
      overlayPng: null,
      classification: null,
      slices: base.slices && { input: base.slices.input, overlay: null },
      boxes: [
        volumetric
          ? { ...box, first_slice: 20, last_slice: 26, world_mm: [1, 2, 3, 9, 9, 9] }
          : box,
        { ...box, score: 0.2, x1: 10, y1: 10, x2: 40, y2: 40 },
      ],
    });
  }
  if (model?.task === "segmentation") {
    return predictionJson({
      truth,
      ...base,
      classification: null,
      segments: [{ class: "spleen", color: "#e6194b", voxels: 151_234, volume_ml: 151.2 }],
    });
  }
  return predictionJson({
    truth,
    ...base,
    inputPng: image(224, false),
    overlayPng: image(224, true),
    notes:
      model?.task === "slide" ? ["Region-level score from a model trained on whole slides."] : [],
  });
}

const server = createServer((req, res) => {
  const url = new URL(req.url ?? "/", "http://mock");
  const parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
  const json = (status: number, body: unknown) => {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(body));
  };
  if (req.method === "GET" && url.pathname === "/health") return res.end("ok");
  if (req.method === "GET" && url.pathname === "/models") return json(200, modelsJson);
  if (req.method === "POST" && url.pathname === "/predict") {
    const request = new Request("http://mock/predict", {
      method: "POST",
      headers: req.headers as Record<string, string>,
      body: Readable.toWeb(req),
      duplex: "half",
    } as RequestInit);
    const multipart = (req.headers["content-type"] ?? "").startsWith("multipart/");
    (multipart ? request.formData() : request.json()).then((body) => {
      const field = (name: string) => (body instanceof FormData ? body.get(name) : body[name]);
      const modelId = String(field("model"));
      if (!modelsJson.some((m) => m.id === modelId)) return json(404, { detail: "no model" });
      if (multipart) return json(200, prediction(modelId, null, 1));
      const demo = demosJson(modelId).find((d) => d.sample_id === field("sample_id"));
      if (!demo) return json(404, { detail: "no demo image" });
      setTimeout(() => json(200, prediction(modelId, demo.truth, seedOf(demo.sample_id))), 300);
    });
    return;
  }
  const model = modelsJson.find((m) => m.id === parts[1]);
  if (parts[0] !== "models" || !model) return json(404, { detail: "not found" });

  const demos = demosJson(model.id);
  if (req.method === "GET" && parts.length === 3 && parts[2] === "demo") return json(200, demos);
  if (req.method === "GET" && parts.length === 4 && parts[3]?.endsWith(".png")) {
    const sampleId = parts[3].slice(0, -".png".length);
    if (!demos.some((d) => d.sample_id === sampleId)) return json(404, { detail: "not found" });
    res.writeHead(200, { "Content-Type": "image/png" });
    return res.end(syntheticPng({ size: 224, seed: seedOf(sampleId), heat: false }));
  }
  return json(404, { detail: "not found" });
});

server.listen(port, () => {
  process.stdout.write(`mock inference API on http://localhost:${port}\n`);
});
