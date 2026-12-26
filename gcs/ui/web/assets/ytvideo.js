// Low data mode (0.4.0): the full-game video on YouTube, used by the editors like a <video> element
// (currentTime, duration, paused, play(), pause(), playbackRate, style, "play" / "pause" /
// "loadedmetadata" events). The page maps its times to game-video seconds with the full-game cut.
window.YTVideo = class YTVideo extends EventTarget {
  constructor(host) {
    super();
    this.host = host; this._t = 0; this._rate = 1; this._want = false; this.p = null; this.ready = false;
    this.inner = document.createElement("div"); host.appendChild(this.inner);
  }
  static api() {
    if (!YTVideo._p) YTVideo._p = new Promise((res, rej) => {
      if (window.YT?.Player) return res();
      const prev = window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady = () => { prev?.(); res(); };
      const s = document.createElement("script"); s.src = "https://www.youtube.com/iframe_api";
      s.onerror = () => rej(new Error("YouTube cannot be reached: is this computer online?"));
      document.head.appendChild(s);
    });
    return YTVideo._p;
  }
  load(id) {
    this.id = id;
    return YTVideo.api().then(() => new Promise(done => {
      this.p = new YT.Player(this.inner, {
        videoId: id, width: "100%", height: "100%",
        playerVars: { rel: 0, modestbranding: 1, playsinline: 1, iv_load_policy: 3, fs: 0, disablekb: 1, origin: location.origin },
        events: {
          onReady: () => { this.ready = true; if (this._t) this.p.seekTo(this._t, true); if (this._rate !== 1) this.p.setPlaybackRate(this._rate);
            this.fire("loadedmetadata"); this.fire("canplay"); done(); },
          onStateChange: e => { if (e.data === 1) { this._want = true; this.fire("play"); } if (e.data === 2 || e.data === 0) { this._want = false; this.fire("pause"); } },
          onError: e => { const ev = new Event("error"); ev.code = e.data; this.dispatchEvent(ev); },
        },
      });
    })).catch(err => { const ev = new Event("error"); ev.message = err.message; this.dispatchEvent(ev); });
  }
  fire(n) { this.dispatchEvent(new Event(n)); }
  get currentTime() { return this.ready ? this.p.getCurrentTime() : this._t; }
  set currentTime(t) { this._t = Math.max(0, t); if (this.ready) this.p.seekTo(this._t, true); }
  get duration() { return this.ready ? this.p.getDuration() : NaN; }
  get paused() { return !this._want; }
  play() { this._want = true; if (this.ready) this.p.playVideo(); return Promise.resolve(); }
  pause() { this._want = false; if (this.ready) this.p.pauseVideo(); }
  get playbackRate() { return this._rate; }
  set playbackRate(r) { this._rate = r; if (this.ready) this.p.setPlaybackRate(r); }
  get style() { return this.host.style; }
  get readyState() { return this.ready ? 4 : 0; }
};
// YouTube second <-> game-video second through the full-game cut ([[video s, game s, length], ...])
window.Cut = class Cut {
  constructor(segs) { this.s = segs || []; }
  toVideo(t) { for (const [v0, a, d] of this.s) if (t >= a && t < a + d) return v0 + t - a; return null; }
  toGame(v) { for (const [v0, a, d] of this.s) if (v >= v0 && v < v0 + d) return a + v - v0; return null; }
  // the nearest game second the video holds (a break between periods: the next period's start)
  snap(t) { let best = null, bd = 1e9; for (const [, a, d] of this.s) { const x = Math.min(Math.max(t, a), a + d - 0.05), dd = Math.abs(x - t); if (dd < bd) { bd = dd; best = x; } } return best ?? t; }
};
