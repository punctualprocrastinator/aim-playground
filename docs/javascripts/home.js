/* AIM Playground homepage motion (docs/overrides/home.html), with anime.js (vendor/, MIT).
   The hero is Huygens' sympathy: two pendulums start out of step and fall into step through the beam they share.
   Nothing moves under prefers-reduced-motion or if anime.js fails to load; the page is complete without JS. */
(function () {
  "use strict";
  var root = document.getElementById("aim-home");
  var anime = window.anime;
  if (!root || !anime) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  document.documentElement.classList.add("aim-anim");

  // 1. The frame and beam draw in.
  var drawables = anime.svg.createDrawable(root.querySelectorAll(".aim-draw"));
  anime.animate(drawables, {
    draw: ["0 0", "0 1"],
    duration: 1100,
    delay: anime.stagger(90),
    ease: "inOutQuad",
  });
  anime.animate(root.querySelectorAll(".aim-pend, .aim-arcs"), {
    opacity: [0, 1],
    duration: 600,
    delay: anime.stagger(120, { start: 700 }),
    ease: "outQuad",
  });

  // 2. The pendulums: same period, a phase gap that the shared beam closes.
  var pendA = root.querySelector("#aim-pend-a");
  var pendB = root.querySelector("#aim-pend-b");
  var beam = root.querySelector(".aim-beam");
  var state = { amp: 0, phase: Math.PI * 0.92 };
  var omega = (2 * Math.PI) / 2400; // one swing every 2.4 s

  anime.animate(state, { amp: 14, duration: 1800, delay: 900, ease: "outQuad" });
  anime.animate(state, { phase: 0, duration: 11000, delay: 2600, ease: "inOutSine" });

  function pivot(el) {
    return el.getAttribute("data-pivot").split(",").map(Number);
  }
  var pa = pivot(pendA), pb = pivot(pendB);
  var t0 = null, running = true, rafId = null;

  function frame(now) {
    if (t0 === null) t0 = now;
    var t = now - t0;
    var a = state.amp * Math.sin(omega * t);
    var b = state.amp * Math.sin(omega * t + state.phase);
    pendA.setAttribute("transform", "rotate(" + a.toFixed(2) + " " + pa[0] + " " + pa[1] + ")");
    pendB.setAttribute("transform", "rotate(" + b.toFixed(2) + " " + pb[0] + " " + pb[1] + ")");
    // the beam answers both swings a little: the coupling medium
    beam.setAttribute("transform", "translate(" + (-(a + b) * 0.09).toFixed(2) + " 0)");
    if (running) rafId = requestAnimationFrame(frame);
  }
  rafId = requestAnimationFrame(frame);

  // Stop when the hero is off screen or the tab is hidden.
  function setRunning(on) {
    if (on === running) return;
    running = on;
    if (on) { t0 = null; rafId = requestAnimationFrame(frame); } else if (rafId) cancelAnimationFrame(rafId);
  }
  var hero = root.querySelector(".aim-hero");
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(function (entries) { setRunning(entries[0].isIntersecting && !document.hidden); })
      .observe(hero);
  }
  document.addEventListener("visibilitychange", function () { setRunning(!document.hidden); });

  // 3. The hero text settles in.
  anime.animate(root.querySelectorAll(".aim-hero__text > *"), {
    opacity: [0, 1],
    y: [18, 0],
    duration: 800,
    delay: anime.stagger(90, { start: 150 }),
    ease: "outQuart",
  });

  // 4. Sections rise in as they reach the viewport.
  var reveal = root.querySelectorAll(".aim-reveal");
  if (!("IntersectionObserver" in window)) {
    reveal.forEach(function (el) { el.style.opacity = 1; });
    return;
  }
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      if (!entry.isIntersecting) return;
      io.unobserve(entry.target);
      anime.animate(entry.target, { opacity: [0, 1], y: [28, 0], duration: 900, ease: "outQuart" });
      anime.animate(entry.target.querySelectorAll("li, p, h3"), {
        opacity: [0, 1],
        y: [10, 0],
        duration: 600,
        delay: anime.stagger(45, { start: 150 }),
        ease: "outQuad",
      });
    });
  }, { threshold: 0.15 });
  reveal.forEach(function (el) { io.observe(el); });
})();
