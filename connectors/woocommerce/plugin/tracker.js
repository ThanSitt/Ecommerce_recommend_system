(function () {
  var cfg = window.YT_CONFIG;
  if (!cfg) return;

  function getCookie(name) {
    var m = document.cookie.match(new RegExp('(?:^|; )' + name + '=([^;]*)'));
    return m ? decodeURIComponent(m[1]) : null;
  }

  // crypto.randomUUID only exists on https or localhost, so a site like
  // http://wootest.local needs this fallback.
  function newId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    var b = crypto.getRandomValues(new Uint8Array(16));
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    var h = Array.from(b, function (x) { return ('0' + x.toString(16)).slice(-2); }).join('');
    return h.slice(0, 8) + '-' + h.slice(8, 12) + '-' + h.slice(12, 16) + '-' + h.slice(16, 20) + '-' + h.slice(20);
  }

  // 1. Anonymous id: first-party cookie, 1 year. PHP reads it for cart and purchase.
  if (!getCookie(cfg.cookie)) {
    document.cookie = cfg.cookie + '=' + newId() + '; path=/; max-age=31536000; SameSite=Lax' +
      (location.protocol === 'https:' ? '; Secure' : '');
  }

  // 2. Product view: sent to this site, not to the core. The cookie goes along automatically.
  if (cfg.productId) {
    fetch(cfg.viewUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ product_id: Number(cfg.productId) }),
      keepalive: true,
    }).catch(function () {});
  }
})();
