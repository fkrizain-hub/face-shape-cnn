(function () {
  const INFO = {
    Oval: { d: "Proporsi seimbang: sedikit lebih panjang dari lebarnya, dagu membulat lembut.", s: "Hampir semua potongan cocok. Coba belahan samping atau poni tipis." },
    Round: { d: "Lebar dan panjang hampir sama, pipi penuh, garis rahang lembut.", s: "Potongan berlapis dan volume di atas memberi kesan lebih panjang." },
    Oblong: { d: "Wajah lebih panjang dari lebarnya; dahi, pipi, dan rahang hampir selebar.", s: "Poni dan volume di sisi wajah menyeimbangkan panjangnya." },
    Heart: { d: "Dahi dan tulang pipi lebar, dagu meruncing.", s: "Poni samping dan potongan sebahu menyeimbangkan dagu." },
    Square: { d: "Dahi dan rahang selebar dengan sudut rahang tegas.", s: "Lapisan lembut dan gelombang melunakkan sudut rahang." }
  };
  const TITLES = { format: "Format tidak didukung", size: "File terlalu besar", camera: "Kamera tidak bisa dipakai", model: "Model tidak tersedia", server: "Server bermasalah" };
  const panel = () => document.getElementById("result-panel");
  const pct = v => Math.round(v * 100);
  const set = html => { panel().innerHTML = html; };

  function renderEmpty() { set('<div class="ph"><span class="star" aria-hidden="true">★</span><p>Hasil muncul di sini</p></div>'); }
  function renderLoading() { set('<div class="ph" role="status"><div class="spin"></div><p>Menganalisis…</p></div>'); }

  // data: {label, confidence (0-1), probs:{Heart,Oblong,Oval,Round,Square}, low_confidence, model?}
  function renderResult(d) {
    if (!d || !INFO[d.label]) return renderError({ error: "server", message: "Respons server tidak dikenali." });
    const low = d.low_confidence || d.confidence < 0.5;
    const sorted = Object.entries(d.probs).filter(([k]) => INFO[k]).sort((a, b) => b[1] - a[1]);
    const shown = low ? sorted.slice(0, 2) : sorted;
    const L = d.label;
    set(`<div class="sticker" style="background:var(--c-${L})">${L}</div>
      <p class="conf">Keyakinan: <b>${pct(d.confidence)}%</b></p>
      ${low ? '<div class="alert warn" role="alert"><b>Hasil kurang yakin.</b> Coba foto dengan pencahayaan dan posisi lebih baik.</div>' : ""}
      <ul class="bars" aria-label="Probabilitas tiap kelas">${shown.map(([k, v]) =>
        `<li><span>${k}</span><div class="bt"><div class="bf" style="width:${pct(v)}%;background:var(--c-${k})"></div></div><span class="bp">${pct(v)}%</span></li>`).join("")}</ul>
      <div class="blk"><h3>Tentang bentuk ini</h3><p>${INFO[L].d}</p></div>
      <div class="blk"><h3>Saran gaya</h3><p>${INFO[L].s}</p></div>`);
    if (d.model) {
      const p = document.createElement("p");
      p.className = "conf";
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = d.model;
      p.append("Model: ", tag);
      panel().querySelector(".conf")?.after(p);
    }
  }

  // data: {error, message}
  function renderError(d) {
    const box = document.createElement("div");
    box.className = "alert err"; box.setAttribute("role", "alert");
    const b = document.createElement("b"); b.textContent = TITLES[d.error] || "Terjadi kesalahan";
    const p = document.createElement("p"); p.textContent = d.message || "";
    box.append(b, p);
    if (d.error === "camera") {
      const a = document.createElement("button");
      a.type = "button"; a.className = "btn"; a.textContent = "Ke tab Unggah";
      a.onclick = () => document.getElementById("tab-upload").click();
      box.append(a);
    }
    panel().replaceChildren(box);
  }
  Object.assign(window, { renderResult, renderError, renderEmpty, renderLoading });
})();
