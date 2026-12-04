// Versión estable para Safari/WebKit en iPhone
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.17.3/dist/";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const video = document.getElementById("video");
const estado = document.getElementById("estado");
const ganadorEl = document.getElementById("ganador");
const desgloseEl = document.getElementById("desglose");
const btnPausa = document.getElementById("btnPausa");

const canvas = document.createElement("canvas");
canvas.width = 128;
canvas.height = 128;
const ctx = canvas.getContext("2d", { willReadFrequently: true });

let session = null;
let clases = [];
let pausado = false;

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = Array.from(logits).map(v => Math.exp(v - maxLogit));
  const suma = exps.reduce((a, b) => a + b, 0);
  return exps.map(v => v / suma);
}

async function iniciar() {
  try {
    estado.textContent = "1/3 Cargando lista de objetos...";
    const respClases = await fetch("clases.json");
    if (!respClases.ok) throw new Error("No se encontró clases.json");
    clases = await respClases.json();

    estado.textContent = "2/3 Preparando red neuronal...";
    session = await ort.InferenceSession.create("./modelo_objetos.onnx", {
      executionProviders: ["wasm"]
    });

    desgloseEl.innerHTML = clases.map((c, i) => `
      <div class="fila-clase">
        <div class="etiqueta"><span>${c}</span><span id="pct-${i}">0.0%</span></div>
        <div class="barra-fondo"><div class="barra-relleno" id="bar-${i}"></div></div>
      </div>
    `).join("");

    estado.textContent = "3/3 Encendiendo cámara...";
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false
    });
    video.srcObject = stream;
    await video.play();

    estado.textContent = "Listo: apunta de cerca a un objeto";
    predecirBucle();
  } catch (err) {
    estado.style.color = "#f87171";
    estado.textContent = "Error: " + err.message;
  }
}

async function predecirBucle() {
  if (!pausado && session && video.readyState >= 2) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const lado = Math.min(vw, vh);
    const sx = (vw - lado) / 2;
    const sy = (vh - lado) / 2;

    ctx.drawImage(video, sx, sy, lado, lado, 0, 0, 128, 128);
    const imgData = ctx.getImageData(0, 0, 128, 128).data;

    const totalPixeles = 128 * 128;
    const floatData = new Float32Array(3 * totalPixeles);

    for (let i = 0; i < totalPixeles; i++) {
      floatData[i] = (imgData[i * 4] / 255.0 - 0.5) / 0.5;
      floatData[totalPixeles + i] = (imgData[i * 4 + 1] / 255.0 - 0.5) / 0.5;
      floatData[2 * totalPixeles + i] = (imgData[i * 4 + 2] / 255.0 - 0.5) / 0.5;
    }

    const tensor = new ort.Tensor("float32", floatData, [1, 3, 128, 128]);
    const resultados = await session.run({ input: tensor });
    const probs = softmax(resultados.output.data);

    let idxMax = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[idxMax]) idxMax = i;
    }

    ganadorEl.textContent = `${clases[idxMax]} (${(probs[idxMax] * 100).toFixed(1)}%)`;

    probs.forEach((p, i) => {
      const porcentaje = (p * 100).toFixed(1) + "%";
      document.getElementById(`pct-${i}`).textContent = porcentaje;
      document.getElementById(`bar-${i}`).style.width = porcentaje;
    });
  }

  setTimeout(predecirBucle, 250);
}

btnPausa.addEventListener("click", () => {
  pausado = !pausado;
  btnPausa.textContent = pausado ? "Reanudar cámara" : "Pausar cámara";
});

iniciar();