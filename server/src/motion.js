/* STL Slapper motion: loading screen, page transitions, scroll reveals and busy states.
   server/app/main.py inlines this into the <head> of every page (the ngrok tunnel can swap a
   separate script for its warning page). It works on the pages as they are written: no page
   needs special markup, and nothing here changes what the tools do. */
(() => {
  const root = document.documentElement;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) {                             // motion.css shows everything straight away
    // the home demo shows its finished state instead of playing
    document.addEventListener("DOMContentLoaded", () => {
      const demo = document.getElementById("demo");
      if (!demo) return;
      demo.dataset.tab = "analyze";
      demo.classList.add("has-file", "held", "pushed", "heat", "results");
      demo.querySelector(".demo-form").dataset.step = "out";
      demo.querySelector(".demo-file").textContent = "bracket.stl";
      demo.querySelectorAll(".demo-tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === "analyze")));
      demo.querySelectorAll(".demo-kpis b").forEach((b) => { b.textContent = b.dataset.to + b.dataset.unit; });
    });
    return;
  }
  root.classList.add("sl-boot");

  const firstVisit = !sessionStorage.getItem("sl-seen");
  const started = performance.now();

  // "interactive" comes before DOMContentLoaded, which waits for module scripts (three.js from a CDN
  // on the tool pages); the page is already parsed by then, so the curtain can lift straight away.
  const ready = (fn) => {
    if (document.readyState !== "loading") return fn();
    const go = () => { if (document.readyState !== "loading") { document.removeEventListener("readystatechange", go); fn(); } };
    document.addEventListener("readystatechange", go);
  };

  // ---------- loading screen (first page of a visit) or curtain (every page after that)
  function buildLoader() {
    const el = document.createElement("div");
    el.className = "sl-loader";
    el.setAttribute("role", "status");
    el.setAttribute("aria-label", "Loading");
    const word = "STL Slapper".split("").map((c, i) =>
      `<span style="animation-delay:${200 + i * 35}ms">${c === " " ? "&nbsp;" : c}</span>`).join("");
    el.innerHTML = `
      <div class="sl-stage">
        <svg class="sl-mark" viewBox="110 40 290 170" aria-hidden="true">
          <path pathLength="1" d="M120 170 L330 120 L390 140 L180 190 Z"/>
          <path pathLength="1" d="M180 190 L180 202 L390 152 L390 140"/>
          <path pathLength="1" d="M120 170 L120 182 L180 202"/>
          <path pathLength="1" d="M120 170 L120 50 L180 70 L180 190"/>
          <path pathLength="1" d="M120 50 L135 46 L195 66 L180 70"/>
          <path pathLength="1" d="M195 66 L195 186 L180 190"/>
          <ellipse pathLength="1" cx="290" cy="150" rx="13" ry="5"/>
          <ellipse pathLength="1" cx="345" cy="137" rx="13" ry="5"/>
          <circle class="ring" cx="184" cy="184" r="6"/>
          <circle cx="184" cy="184" r="6"/>
        </svg>
        <div class="sl-word">${word}<span class="dot" style="animation-delay:${200 + 11 * 35}ms">.</span></div>
      </div>
      <span class="sl-tag">FIND THE WEAK SPOT</span>
      <span class="sl-count">000</span>
      <div class="sl-bar"></div>`;
    return el;
  }

  function buildCurtain(cover) {
    const el = document.createElement("div");
    el.className = "sl-curtain" + (cover ? " cover" : "");
    el.innerHTML = '<div class="sl-curtain-word">STL Slapper<span>.</span></div>';
    return el;
  }

  function finishBoot(overlay) {
    root.classList.add("sl-ready");
    root.classList.remove("sl-boot");
    document.body.classList.add("sl-play");
    overlay.classList.add("out");
    overlay.addEventListener("transitionend", (e) => { if (e.target === overlay) overlay.remove(); });
    setTimeout(() => overlay.remove(), 1600);
  }

  ready(() => {
    prepareHero();
    prepareReveals();
    prepareHeader();
    watchBusy();
    runDemo();

    if (firstVisit) {
      sessionStorage.setItem("sl-seen", "1");
      const loader = buildLoader();
      document.body.appendChild(loader);
      root.classList.add("sl-ready");     // the real loader is up; drop the plain cover
      const count = loader.querySelector(".sl-count");
      const bar = loader.querySelector(".sl-bar");
      const minTime = 1500;
      let loaded = document.readyState === "complete";
      window.addEventListener("load", () => { loaded = true; }, { once: true });
      const tick = (now) => {
        const t = now - started;
        // the counter runs to 90 on its own and only finishes once the page has loaded
        let p = Math.min(t / minTime, 1) * 90;
        if (loaded && t >= minTime) p = 100;
        count.textContent = String(Math.round(p)).padStart(3, "0");
        bar.style.transform = `scaleX(${p / 100})`;
        if (p >= 100) setTimeout(() => finishBoot(loader), 200);
        else if (t > 6000) finishBoot(loader);         // never hold the page hostage
        else requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
      setTimeout(() => { if (loader.isConnected && !loader.classList.contains("out")) finishBoot(loader); }, 6000);
    } else {
      const curtain = buildCurtain(false);
      document.body.appendChild(curtain);
      root.classList.add("sl-ready");
      void curtain.offsetWidth;                 // commit the covered state, then let it rise
      finishBoot(curtain);
    }
  });

  // leaving the page: a curtain rises from below, then the browser navigates
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[href]");
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (a.target && a.target !== "_self") return;
    if (a.hasAttribute("download")) return;
    const url = new URL(a.href, location.href);
    if (url.origin !== location.origin) return;
    if (url.pathname === location.pathname && url.search === location.search) return;   // same page or #anchor
    if (url.pathname.startsWith("/static/") || url.pathname.startsWith("/api/")) return;
    e.preventDefault();
    const curtain = buildCurtain(true);
    document.body.appendChild(curtain);
    void curtain.offsetWidth;
    curtain.classList.add("in");
    setTimeout(() => { location.href = url.href; }, 520);
  });

  // coming back with the back button can restore a page that still has the curtain on it
  window.addEventListener("pageshow", (e) => {
    if (!e.persisted) return;
    document.querySelectorAll(".sl-curtain, .sl-loader").forEach((n) => n.remove());
    root.classList.remove("sl-boot");
    root.classList.add("sl-ready");
  });

  // smooth scrolling for in-page links such as "How it works"
  document.addEventListener("click", (e) => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const target = document.getElementById(a.getAttribute("href").slice(1));
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: "smooth", block: "start" });
    history.replaceState(null, "", a.getAttribute("href"));
  });

  // ---------- hero
  function splitWords(el, baseDelay) {
    if (!el || el.dataset.split) return;
    el.dataset.split = "1";
    el.classList.add("sl-split");
    el.style.setProperty("--base", baseDelay + "ms");
    const words = el.textContent.trim().split(/\s+/);
    el.innerHTML = words.map((w, i) => `<span class="w"><span style="--i:${i}">${w}</span></span>`).join(" ");
    el.setAttribute("aria-label", words.join(" "));
  }

  function prepareHero() {
    const base = firstVisit ? 250 : 150;
    const h1 = document.querySelector(".intro h1, .page-title h1");
    splitWords(h1, base);
    const after = document.querySelectorAll(".intro .lead, .intro .actions, .page-title > p, .page-title .prose, .intro .demo");
    after.forEach((el, i) => { el.classList.add("sl-hero-fade"); el.style.setProperty("--d", (base + 450 + i * 120) + "ms"); });
  }

  // ---------- home demo: plays Check a part, then Analyze a part, over and over
  function runDemo() {
    const demo = document.getElementById("demo");
    if (!demo) return;
    const $ = (sel) => demo.querySelector(sel);
    const stage = $(".demo-stage"), svg = $(".demo-view svg"), cursor = $(".demo-cursor"), chip = $(".demo-chip");
    const form = $(".demo-form"), stateEl = $(".demo-state"), fileEl = $(".demo-file");
    const tabs = demo.querySelectorAll(".demo-tabs button");
    const STOP = {};
    let token = 0, visible = true, cur = [0, 0];

    new IntersectionObserver(([en]) => { visible = en.isIntersecting; }).observe(demo);

    // waits that pause while the demo is off screen and stop when a tab is clicked
    const wait = async (ms, t) => {
      let left = ms;
      while (left > 0) {
        if (t !== token) throw STOP;
        const step = Math.min(left, 80);
        await new Promise((r) => setTimeout(r, step));
        if (visible && !document.hidden) left -= step;
      }
      if (t !== token) throw STOP;
    };
    const rel = (x, y) => { const r = stage.getBoundingClientRect(); return [x - r.left, y - r.top]; };
    const pt = (x, y) => { const p = new DOMPoint(x, y).matrixTransform(svg.getScreenCTM()); return rel(p.x, p.y); };
    const at = (el) => { const r = el.getBoundingClientRect(); return rel(r.left + Math.min(r.width / 2, 60), r.top + r.height / 2); };
    const place = (el, [x, y]) => { el.style.transform = `translate(${x}px, ${y}px)`; };

    async function move(t, to, ms = 850) {
      cursor.style.transitionDuration = ms + "ms";
      chip.style.transition = `transform ${ms}ms cubic-bezier(.65, 0, .35, 1), opacity .3s ease`;
      place(cursor, to); cur = to;
      if (demo.classList.contains("carry")) place(chip, [to[0] + 12, to[1] + 16]);
      await wait(ms + 60, t);
    }
    async function click(t, btn) {
      cursor.classList.add("click");
      if (btn) btn.classList.add("press");
      await wait(170, t);
      cursor.classList.remove("click");
      if (btn) btn.classList.remove("press");
    }
    async function type(t, el, text, speed = 34) {
      el.classList.add("focus");
      for (const ch of text) { el.textContent += ch; await wait(speed, t); }
      el.classList.remove("focus");
    }
    const setState = (text, kind = "") => { stateEl.textContent = text; stateEl.className = "state demo-state" + (kind ? " " + kind : ""); };

    function reset(tab) {
      demo.className = "demo playing";
      demo.dataset.tab = tab;
      tabs.forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
      demo.querySelectorAll(".demo-input, .demo-field, .demo-msg .txt").forEach((el) => { el.textContent = ""; el.classList.remove("focus", "flash"); });
      demo.querySelectorAll(".demo-btn").forEach((b) => b.classList.remove("on", "press"));
      $(".demo-a").classList.remove("thinking");
      demo.querySelectorAll(".demo-kpis b").forEach((b) => { b.textContent = "0"; });
      form.dataset.step = "qs";
      fileEl.textContent = "No file yet";
      setState("Waiting for a file");
      chip.style.transition = "none"; chip.style.opacity = "0";
      const r = stage.getBoundingClientRect();
      cursor.style.transitionDuration = "0ms";
      cur = [r.width - 40, 150];
      place(cursor, cur);
    }

    async function upload(t) {
      await wait(500, t);
      chip.style.transition = "none";
      place(chip, [cur[0] + 12, cur[1] + 16]);
      chip.style.opacity = "1";
      demo.classList.add("carry");
      await wait(350, t);
      await move(t, at($(".demo-drop")), 1000);
      demo.classList.add("drag");
      await wait(250, t);
      demo.classList.remove("carry", "drag");
      chip.style.opacity = "0";
      fileEl.textContent = "bracket.stl";
      setState("Uploading…");
      demo.classList.add("has-file");
      await wait(800, t);
      setState("Ready", "ok");
      await wait(400, t);
    }

    async function checkPart(t) {
      reset("check");
      await upload(t);
      await move(t, pt(184, 184));
      await click(t);
      demo.classList.add("picked");
      await wait(600, t);
      const input = $(".demo-input"), ask = $(".demo-ask .demo-btn");
      await move(t, at(input), 700);
      await click(t);
      await type(t, input, "Can it hold 5 kg here?");
      await move(t, at(ask), 500);
      await click(t, ask);
      $(".demo-q .txt").textContent = input.textContent;
      input.textContent = "";
      demo.classList.add("asked");
      await wait(350, t);
      const a = $(".demo-a"), atxt = $(".demo-a .txt");
      a.classList.add("thinking"); atxt.textContent = "Thinking…"; demo.classList.add("answering");
      setState("Thinking…");
      await move(t, pt(330, 75), 900);
      await wait(700, t);
      a.classList.remove("thinking"); atxt.textContent = "";
      setState("Answering…");
      await type(t, atxt, "Probably not as drawn. The plate bends right at this inside corner, and the sharp corner is where it will crack. Add a fillet or a rib along the back, and print it on its side.", 14);
      setState("Answered", "ok");
      await wait(3800, t);
    }

    async function analyzePart(t) {
      reset("analyze");
      await upload(t);
      const fields = demo.querySelectorAll(".demo-qs .demo-field");
      for (let i = 0; i < 2; i++) {
        await move(t, at(fields[i]), 600);
        await click(t);
        fields[i].textContent = fields[i].dataset.v;
        fields[i].classList.add("flash");
        await wait(300, t);
        fields[i].classList.remove("flash");
      }
      await move(t, at(fields[2]), 600);
      await click(t);
      await type(t, fields[2], fields[2].dataset.v, 30);
      await wait(500, t);
      form.dataset.step = "bc";
      await wait(600, t);
      const held = $(".b-held"), push = $(".b-push"), run = $(".b-run");
      await move(t, at(held), 700); await click(t, held); held.classList.add("on");
      await move(t, pt(121, 120), 800); await click(t); demo.classList.add("held"); held.classList.remove("on");
      await wait(400, t);
      await move(t, at(push), 800); await click(t, push); push.classList.add("on");
      await move(t, pt(362, 131), 900); await click(t); demo.classList.add("pushed"); push.classList.remove("on");
      await wait(500, t);
      await move(t, at(run), 900); await click(t, run);
      setState("Meshing and solving…");
      demo.classList.add("meshing");
      await move(t, [cur[0] - 60, cur[1] + 30], 700);
      await wait(1500, t);
      demo.classList.remove("meshing");
      demo.classList.add("heat");
      setState("Done in 2.3 s", "ok");
      await wait(900, t);
      form.dataset.step = "out";
      await wait(100, t);
      demo.classList.add("results");
      const bs = demo.querySelectorAll(".demo-kpis b");
      const t0 = performance.now();
      while (true) {
        const k = Math.min((performance.now() - t0) / 900, 1), e = 1 - Math.pow(1 - k, 3);
        bs.forEach((b) => { const to = parseFloat(b.dataset.to), dec = b.dataset.to.includes(".") ? 1 : 0;
          b.textContent = (to * e).toFixed(dec) + b.dataset.unit; });
        if (k >= 1) break;
        await wait(30, t);
      }
      await wait(4500, t);
    }

    async function loop(first, delay) {
      const t = ++token;
      let tab = first;
      try {
        await wait(delay, t);
        while (true) {
          await (tab === "check" ? checkPart(t) : analyzePart(t));
          tab = tab === "check" ? "analyze" : "check";
        }
      } catch (e) { if (e !== STOP) throw e; }
    }
    tabs.forEach((b) => b.addEventListener("click", () => { reset(b.dataset.tab); loop(b.dataset.tab, 300); }));
    reset("check");
    loop("check", firstVisit ? 2400 : 900);
  }

  // ---------- scroll reveals
  function prepareReveals() {
    const groups = [
      ".block h2", ".block .wrap > p", ".block .actions", ".block .prose",
      ".ask-grid > .ask", ".steps > li", ".two-col > div", ".roadmap > li", ".people tr",
      ".plain-list > li", ".running", "footer .wrap > span",
    ];
    const els = document.querySelectorAll(groups.join(","));
    els.forEach((el) => {
      if (el.closest(".intro, .page-title")) return;
      el.setAttribute("data-reveal", "");
      // stagger siblings of the same kind so a grid fills in left to right
      const sibs = Array.from(el.parentElement.children).filter((s) => s.tagName === el.tagName);
      el.style.setProperty("--stagger", Math.min(sibs.indexOf(el), 6));
    });
    const io = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (!en.isIntersecting) return;
        en.target.classList.add("in");
        io.unobserve(en.target);
        setTimeout(() => en.target.classList.add("settled"), 1600);
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.12 });
    document.querySelectorAll("[data-reveal]").forEach((el) => io.observe(el));
  }

  // ---------- header and scroll progress
  function prepareHeader() {
    const head = document.querySelector(".site-head");
    // the tool pages keep their viewer pinned to the top, so the header stays put there
    const toolPage = document.querySelector(".intake-grid, .workspace");
    if (head && !toolPage) root.classList.add("sl-sticky");
    const bar = document.createElement("div");
    bar.className = "sl-progress";
    document.body.appendChild(bar);
    let last = window.scrollY, ticking = false;
    const update = () => {
      ticking = false;
      const y = window.scrollY;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.transform = `scaleX(${max > 0 ? Math.min(y / max, 1) : 0})`;
      if (head && !toolPage) {
        head.classList.toggle("scrolled", y > 8);
        if (y > 160 && y > last + 4) head.classList.add("tucked");
        else if (y < last - 4 || y < 160) head.classList.remove("tucked");
      }
      last = y;
    };
    window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
    update();
  }

  // ---------- busy states: any status that ends in "…" spins until it changes
  function watchBusy() {
    const mark = (el) => {
      const busy = /…\s*$|\.\.\.\s*$/.test(el.textContent);
      el.classList.toggle("sl-busy", busy);
      const head = el.closest(".panel-head");
      if (head) head.classList.toggle("sl-busy", busy);
    };
    const states = document.querySelectorAll(".state");
    const mo = new MutationObserver((muts) => muts.forEach((m) => {
      const el = m.target.nodeType === 1 ? m.target : m.target.parentElement;
      if (el && el.classList.contains("state")) mark(el);
    }));
    states.forEach((el) => { mark(el); mo.observe(el, { childList: true, characterData: true, subtree: true, attributes: true, attributeFilter: ["class"] }); });
  }
})();
