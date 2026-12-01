(function () {
  const USE_MOCK = false;  // POST /predict mengembalikan JSON sesuai kontrak
  const MAX = 5 * 1024 * 1024, OK = ["image/jpeg", "image/png"];
  const $ = id => document.getElementById(id);
  let blob = null, stream = null, url = null;
  const MOCK = {
    ok: { label: "Oval", confidence: 0.87, low_confidence: false, probs: { Oval: .87, Round: .05, Oblong: .04, Heart: .03, Square: .01 } },
    low: { label: "Round", confidence: 0.41, low_confidence: true, probs: { Round: .41, Oval: .33, Square: .12, Heart: .08, Oblong: .06 } }
  };
  const ERR = {
    format: { error: "format", message: "Format tidak didukung. Gunakan gambar JPG atau PNG." },
    size: { error: "size", message: "File terlalu besar. Maksimal 5 MB, kecilkan dulu lalu unggah lagi." },
    camera: { error: "camera", message: "Akses kamera ditolak atau tidak tersedia. Gunakan tab Unggah Gambar." }
  };
  const SAMPLE = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 120'%3E%3Crect width='100' height='120' fill='%236BCBFF'/%3E%3Cellipse cx='50' cy='60' rx='28' ry='38' fill='%23FFD93D' stroke='%23000' stroke-width='4'/%3E%3C/svg%3E";

  function hasModel() { const sel = $("model-select"); return !sel || (!sel.disabled && Boolean(sel.value)); }
  function show(src) { $("preview").src = src; $("preview").hidden = false; $("btn-analyze").disabled = !hasModel(); }
  function setFile(f) {
    if (!OK.includes(f.type)) return renderError(ERR.format);
    if (f.size > MAX) return renderError(ERR.size);
    blob = f; if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(f); show(url); renderEmpty();
  }

  function stopCam() { if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; } }
  async function startCam() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      $("video").srcObject = stream;
    } catch (e) { tab("upload"); renderError(ERR.camera); }
  }
  function tab(which) {
    const cam = which === "camera";
    $("tab-upload").classList.toggle("active", !cam); $("tab-camera").classList.toggle("active", cam);
    $("tab-upload").setAttribute("aria-selected", !cam); $("tab-camera").setAttribute("aria-selected", cam);
    $("pane-upload").hidden = cam; $("pane-camera").hidden = !cam;
    if (cam) startCam(); else stopCam();
  }
  $("tab-upload").onclick = () => tab("upload");
  $("tab-camera").onclick = () => tab("camera");

  $("btn-pick").onclick = e => { e.stopPropagation(); $("file-input").click(); };
  $("file-input").onchange = e => { if (e.target.files[0]) setFile(e.target.files[0]); };
  const dz = $("drop-zone");
  dz.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file-input").click(); } };
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", e => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });

  $("btn-capture").onclick = () => {
    const v = $("video"); if (!v.videoWidth) return;
    const c = $("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext("2d").drawImage(v, 0, 0);
    c.toBlob(b => { blob = b; if (url) URL.revokeObjectURL(url); url = URL.createObjectURL(b); show(url); $("stage").hidden = true; }, "image/jpeg", 0.92);
  };
  $("btn-retake").onclick = () => { blob = null; $("preview").hidden = true; $("btn-analyze").disabled = true; $("stage").hidden = false; };

  $("btn-analyze").onclick = async () => {
    if (!blob) return;
    const sel = $("model-select");
    if (sel && !sel.value) return renderError({ error: "model", message: "Tidak ada model yang tersedia." });
    const btn = $("btn-analyze"); btn.disabled = true; btn.setAttribute("aria-busy", "true"); renderLoading();
    try {
      let data;
      if (USE_MOCK) { await new Promise(r => setTimeout(r, 1200)); data = MOCK.ok; }
      else {
        const fd = new FormData();
        fd.append("image", blob, "foto.jpg");
        if (sel && sel.value) fd.append("model", sel.value);
        data = await (await fetch("/predict", { method: "POST", body: fd })).json();
      }
      data.error ? renderError(data) : renderResult(data);
    } catch (e) { renderError({ error: "server", message: "Server tidak dapat dihubungi. Coba lagi." }); }
    btn.disabled = !hasModel(); btn.removeAttribute("aria-busy");
  };

  $("btn-reset").onclick = () => {
    blob = null; if (url) URL.revokeObjectURL(url); url = null;
    $("preview").hidden = true; $("preview").removeAttribute("src"); $("file-input").value = "";
    $("btn-analyze").disabled = true; $("stage").hidden = false; renderEmpty();
  };

  // Mode demo: ?state=empty|selected|loading|success|low|error-format|error-size|error-camera
  renderEmpty();
  const s = new URLSearchParams(location.search).get("state");
  if (s === "selected" || s === "loading") { blob = new Blob(); show(SAMPLE); }
  if (s === "loading") renderLoading();
  if (s === "success") { blob = new Blob(); show(SAMPLE); renderResult(MOCK.ok); }
  if (s === "low") { blob = new Blob(); show(SAMPLE); renderResult(MOCK.low); }
  if (s && s.startsWith("error-")) renderError(ERR[s.slice(6)] || ERR.format);
})();
