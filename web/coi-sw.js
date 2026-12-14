// 同一オリジン専用の軽量 COOP/COEP 付与 Service Worker（GitHub Pages 等のカスタムヘッダ不可環境向け）
// Hugging Face などの外部オリジンへの大容量通信は素通りさせる。

self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") {
    return;
  }
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) {
    return;
  }
  event.respondWith(
    fetch(req)
      .then((res) => {
        if (res.status === 0) return res;
        const headers = new Headers(res.headers);
        headers.set("Cross-Origin-Opener-Policy", "same-origin");
        headers.set("Cross-Origin-Embedder-Policy", "require-corp");
        headers.set("Cross-Origin-Resource-Policy", "same-origin");
        if (url.pathname.endsWith("/engine.html")) {
          // エンジンページは他サイトへの埋め込みを禁止（クリックジャッキング対策）
          headers.set("Content-Security-Policy", "frame-ancestors 'none'");
          headers.set("X-Frame-Options", "DENY");
        }
        return new Response(res.body, {
          status: res.status,
          statusText: res.statusText,
          headers,
        });
      })
      .catch((err) => {
        console.error("[coi-sw] fetch failed:", req.url, err);
        throw err;
      })
  );
});
