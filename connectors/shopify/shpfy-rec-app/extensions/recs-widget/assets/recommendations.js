// Fills every Recommendations block on the page. The proxy path (/apps/recs in
// production) is on the shop's own domain: Shopify forwards it, signed, to our app
// (app/routes/proxy.recs.ts), which answers with ready-to-show products.
// It comes from the block's settings, because the dev and prod apps each own a
// different path on the same store.

function formatPrice(price) {
  try {
    return new Intl.NumberFormat(document.documentElement.lang || undefined, {
      style: "currency",
      currency: price.currencyCode,
    }).format(Number(price.amount));
  } catch {
    return `${price.amount} ${price.currencyCode}`;
  }
}

// Built with DOM nodes, not innerHTML: titles come from the merchant and are never
// interpreted as HTML.
function productCard(product) {
  const card = document.createElement("a");
  card.className = "recs-widget__card";
  card.href = product.url;

  if (product.image) {
    const img = document.createElement("img");
    img.className = "recs-widget__image";
    img.src = product.image;
    img.alt = product.imageAlt;
    img.loading = "lazy";
    card.append(img);
  }

  const title = document.createElement("span");
  title.className = "recs-widget__title";
  title.textContent = product.title;

  const price = document.createElement("span");
  price.className = "recs-widget__price";
  price.textContent = formatPrice(product.price);

  card.append(title, price);
  return card;
}

for (const box of document.querySelectorAll(".recs-widget")) {
  const path = box.dataset.proxyPath || "/apps/recs";
  const status = box.querySelector(".recs-widget__status");
  fetch(`${path}?item_id=${encodeURIComponent(box.dataset.itemId)}`)
    .then((res) => res.json())
    .then((data) => {
      if (!data.products || data.products.length === 0) {
        // Nothing to recommend yet: hide the whole block rather than show an empty heading.
        box.hidden = true;
        return;
      }
      const grid = document.createElement("div");
      grid.className = "recs-widget__grid";
      grid.append(...data.products.map(productCard));
      status.replaceWith(grid);
    })
    .catch(() => {
      // A visitor never sees an error; the block just disappears.
      box.hidden = true;
    });
}
