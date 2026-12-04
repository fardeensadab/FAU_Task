(function () {
  "use strict";
  const cfg = window.SITE_CONFIG || {};
  const base = cfg.mediaBase || "assets/";
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------------------------------------------------------------- media base
  // Every element marked data-media points at assets/...; swap the prefix when the
  // media is hosted somewhere else (see config.js).
  function mediaUrl(path) {
    return path.startsWith("assets/") ? base + path.slice("assets/".length) : path;
  }
  if (base !== "assets/") {
    document.querySelectorAll("[data-media]").forEach((el) => {
      ["src", "poster", "href"].forEach((attr) => {
        const v = el.getAttribute(attr);
        if (v) el.setAttribute(attr, mediaUrl(v));
      });
    });
  }

  // ---------------------------------------------------------------- helpers
  const fmt = (s) => {
    s = Math.max(0, s || 0);
    const m = Math.floor(s / 60);
    const r = s - m * 60;
    return m + ":" + (r < 10 ? "0" : "") + r.toFixed(1);
  };
  const fmtWhole = (s) => {
    s = Math.round(s || 0);
    return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
  };
  const press = (buttons, active) => buttons.forEach((b) => b.setAttribute("aria-pressed", String(b === active)));

  // ---------------------------------------------------------------- player
  function Player(root, sources) {
    const screens = root.querySelector(".player__screens");
    const screenA = root.querySelector('[data-screen="a"]');
    const screenB = root.querySelector('[data-screen="b"]');
    const vA = screenA.querySelector("video");
    const vB = screenB ? screenB.querySelector("video") : null;
    const playBtn = root.querySelector('[data-act="play"]');
    const fsBtn = root.querySelector('[data-act="fullscreen"]');
    const scrub = root.querySelector(".scrub");
    const timeEl = root.querySelector("[data-time]");
    const rateBtns = [...root.querySelectorAll("[data-rate]")];
    const yearBtns = [...root.querySelectorAll("[data-year]")];
    const viewBtns = [...root.querySelectorAll("[data-view]")];
    const blurBtn = root.querySelector("[data-blur]");
    let year = "2019", view = "boxes", blur = true, rate = 1, scrubbing = false;

    const active = () => (year === "both" ? [vA, vB] : [vA]);
    const playing = () => !vA.paused;

    function render() {
      root.classList.toggle("is-playing", playing());
      playBtn.setAttribute("aria-label", playing() ? "Pause" : "Play");
      const d = vA.duration || 30;
      if (!scrubbing) scrub.value = vA.currentTime;
      scrub.max = d;
      timeEl.textContent = fmt(vA.currentTime) + " / " + fmtWhole(d);
    }

    function setSources() {
      if (!sources) return;
      const wasPlaying = playing();
      const t = vA.currentTime || 0;
      const yA = year === "both" ? "2019" : year;
      const a = sources(view, yA, blur);
      const changed = new Set();
      if (vA.getAttribute("src") !== a.src) {
        changed.add(vA);
        vA.src = a.src; vA.poster = a.poster;
        screenA.querySelector("[data-tag]").textContent = yA;
        screenA.querySelector(".dot").className = "dot dot--" + yA.slice(2);
      }
      if (vB) {
        const b = sources(view, "2025", blur);
        if (vB.getAttribute("src") !== b.src) { changed.add(vB); vB.src = b.src; vB.poster = b.poster; }
        vB.preload = year === "both" ? "auto" : "none";
        screenB.hidden = year !== "both";
      }
      screens.classList.toggle("is-pair", year === "both");
      active().forEach((v) => {
        v.playbackRate = rate;
        const seek = () => { try { v.currentTime = Math.min(t, (v.duration || 30) - 0.1); } catch (e) {} };
        // a new source starts at 0: jump to the same moment once it has loaded
        if (changed.has(v) || v.readyState < 1) v.addEventListener("loadedmetadata", seek, { once: true }); else seek();
        if (wasPlaying) v.play().catch(() => {});
      });
      if (!wasPlaying && vB && year !== "both") vB.pause();
      if (year !== "both" && vB) vB.pause();
      render();
    }

    function toggle() {
      if (playing()) active().forEach((v) => v.pause());
      else {
        if (vB && year === "both") vB.currentTime = vA.currentTime;
        active().forEach((v) => v.play().catch(() => {}));
      }
    }

    playBtn.addEventListener("click", toggle);
    screens.addEventListener("click", toggle);
    ["play", "pause", "timeupdate", "loadedmetadata", "seeked"].forEach((e) => vA.addEventListener(e, render));
    // keep the second screen in step with the first
    vA.addEventListener("timeupdate", () => {
      if (vB && year === "both" && Math.abs(vB.currentTime - vA.currentTime) > 0.2) vB.currentTime = vA.currentTime;
    });

    scrub.addEventListener("input", () => {
      scrubbing = true;
      active().forEach((v) => { v.currentTime = Number(scrub.value); });
      timeEl.textContent = fmt(Number(scrub.value)) + " / " + fmtWhole(vA.duration || 30);
    });
    scrub.addEventListener("change", () => { scrubbing = false; });

    rateBtns.forEach((b) => b.addEventListener("click", () => {
      rate = Number(b.dataset.rate);
      press(rateBtns, b);
      active().forEach((v) => { v.playbackRate = rate; });
    }));
    yearBtns.forEach((b) => b.addEventListener("click", () => { year = b.dataset.year; press(yearBtns, b); setSources(); }));
    viewBtns.forEach((b) => b.addEventListener("click", () => { view = b.dataset.view; press(viewBtns, b); setSources(); }));
    if (blurBtn) blurBtn.addEventListener("click", () => {
      blur = !blur;
      blurBtn.setAttribute("aria-checked", String(blur));
      setSources();
    });

    // full screen: the whole player (both screens and controls); iPhone falls back to the video itself
    fsBtn.addEventListener("click", () => {
      if (document.fullscreenElement) { document.exitFullscreen(); return; }
      if (root.requestFullscreen) root.requestFullscreen().catch(() => {});
      else if (root.webkitRequestFullscreen) root.webkitRequestFullscreen();
      else if (vA.webkitEnterFullscreen) vA.webkitEnterFullscreen();
    });
    document.addEventListener("fullscreenchange", () => {
      fsBtn.setAttribute("aria-label", document.fullscreenElement === root ? "Exit full screen" : "Full screen");
    });

    root.addEventListener("keydown", (e) => {
      if (e.target.closest("input, button") && e.key === " ") return;
      if (e.key === " " || e.key === "k") { e.preventDefault(); toggle(); }
      if (e.key === "f") fsBtn.click();
    });

    // play when visible (muted, looping); never autoplay when reduced motion is requested
    if (!reduceMotion && "IntersectionObserver" in window) {
      let user = false;
      [playBtn, screens].forEach((el) => el.addEventListener("click", () => { user = true; }));
      new IntersectionObserver((entries) => {
        entries.forEach((en) => {
          if (user) return;
          if (en.isIntersecting && en.intersectionRatio > 0.5) active().forEach((v) => v.play().catch(() => {}));
          else active().forEach((v) => v.pause());
        });
      }, { threshold: [0, 0.5, 1] }).observe(root);
    }
    render();
    return { setSources };
  }

  const mainRoot = document.querySelector('[data-player="main"]');
  if (mainRoot) {
    Player(mainRoot, (view, y, blur) => {
      // same 30 s window either way: blurred clips and their unblurred twins
      const name = view === "speed" ? (blur ? "speed_" : "speed_clear_") + y : (blur ? "boxes_blur_" : "boxes_clear_") + y;
      return { src: mediaUrl("assets/videos/" + name + ".mp4"), poster: mediaUrl("assets/videos/" + name + ".jpg") };
    });
  }
  const predRoot = document.querySelector('[data-player="prediction"]');
  if (predRoot) Player(predRoot, null);

  // clip windows written by scripts/make_web_media.py
  fetch(mediaUrl("assets/clips.json")).then((r) => (r.ok ? r.json() : null)).then((c) => {
    if (!c) return;
    const span = (s) => fmtWhole(s) + " to " + fmtWhole(s + 30);
    const note = document.querySelector("[data-clipnote]");
    if (note && c.clip2019 && c.clip2025) {
      note.textContent = "2019 clip: " + span(c.clip2019.start_s) + " of the recording. 2025 clip: " + span(c.clip2025.start_s) + ".";
    }
  }).catch(() => {});

  // ---------------------------------------------------------------- key-number bars
  document.querySelectorAll(".pair").forEach((p) => {
    const a = Number(p.dataset.a), b = Number(p.dataset.b), max = Math.max(a, b) || 1;
    const bars = p.querySelectorAll(".bar span");
    const set = () => { bars[0].style.setProperty("--w", (80 * a / max) + "%"); bars[1].style.setProperty("--w", (80 * b / max) + "%"); };
    if (reduceMotion || !("IntersectionObserver" in window)) { set(); return; }
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { set(); io.disconnect(); } }, { threshold: 0.4 });
    io.observe(p);
  });

  // ---------------------------------------------------------------- figure lightbox
  const box = document.querySelector(".lightbox");
  if (box && box.showModal) {
    const img = document.createElement("img");
    img.alt = "";
    box.appendChild(img);
    document.querySelectorAll("[data-full]").forEach((btn) => {
      const src = btn.querySelector("img");
      btn.setAttribute("aria-label", "Enlarge: " + src.alt);
      btn.addEventListener("click", () => { img.src = src.currentSrc || src.src; img.alt = src.alt; box.showModal(); });
    });
    box.querySelector(".lightbox__close").addEventListener("click", () => box.close());
    box.addEventListener("click", (e) => { if (e.target === box) box.close(); });
  }
})();
