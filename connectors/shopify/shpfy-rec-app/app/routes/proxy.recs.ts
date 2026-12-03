import type { LoaderFunctionArgs } from "react-router";
import prisma from "../db.server";
import { logUnknownKey } from "../core-client.server";
import { authenticate } from "../shopify.server";

// How many products the widget shows.
const PRODUCTS_SHOWN = 3;

// The core returns bare product IDs (the platform-neutral contract); this turns them into
// what the widget shows. Done here, in the connector, so the core never knows about Shopify.
const PRODUCTS_QUERY = `#graphql
  query RecommendedProducts($ids: [ID!]!) {
    nodes(ids: $ids) {
      ... on Product {
        title
        handle
        status
        featuredImage { url(transform: { maxWidth: 400 }) altText }
        priceRangeV2 { minVariantPrice { amount currencyCode } }
      }
    }
  }`;

type ProductNode = {
  title: string;
  handle: string;
  status: string;
  featuredImage: { url: string; altText: string | null } | null;
  priceRangeV2: { minVariantPrice: { amount: string; currencyCode: string } };
};

export type RecommendedProduct = {
  title: string;
  url: string;
  image: string | null;
  imageAlt: string;
  price: { amount: string; currencyCode: string };
};

// GET shop.com/apps/recs?item_id=123 arrives here through the App Proxy.
// The shop's core API key is added here, on the server, so the browser never sees it.
export const loader = async ({ request }: LoaderFunctionArgs) => {
  // Rejects requests whose signature doesn't match (not forwarded by Shopify).
  // `admin` is the shop's Admin API client (undefined if the shop has no stored session).
  const { admin } = await authenticate.public.appProxy(request);

  const params = new URL(request.url).searchParams;
  const itemId = params.get("item_id");
  if (!itemId) {
    return Response.json({ error: "item_id is required" }, { status: 400 });
  }

  // Shopify adds `shop` to every proxied request, and it is covered by the signature
  // checked above, so it can be trusted (unlike a shop name sent by the browser).
  const shop = params.get("shop");
  const registered = shop
    ? await prisma.shop.findUnique({ where: { shop } })
    : null;
  if (!registered) {
    // Installed, but registering with the core failed (it retries on the next
    // afterAuth). The visitor just sees no recommendations.
    console.error(`no core store for ${shop}; showing no recommendations`);
    return Response.json({ products: [] });
  }

  const url = new URL("/v1/recommendations", process.env.CORE_API_URL);
  url.searchParams.set("item_id", itemId);
  // A few spare, because drafts and deleted products are dropped below.
  url.searchParams.set("n", String(PRODUCTS_SHOWN + 5));

  const response = await fetch(url, {
    headers: { Authorization: `Bearer ${registered.coreApiKey}` },
    signal: AbortSignal.timeout(5000),
  });
  if (!response.ok) {
    console.error(`Core API returned ${response.status} for item ${itemId}`);
    if (response.status === 401) logUnknownKey(registered.shop);
    return Response.json({ products: [] }, { status: 502 });
  }

  const { items } = (await response.json()) as { items: string[] };
  if (items.length === 0) {
    return Response.json({ products: [] });
  }
  if (!admin) {
    console.error(`no Admin API session for ${shop}; showing no recommendations`);
    return Response.json({ products: [] });
  }

  // The core stores the plain number the pixel sends; the Admin API wants the GID.
  const result = await admin.graphql(PRODUCTS_QUERY, {
    variables: { ids: items.map((id) => `gid://shopify/Product/${id}`) },
  });
  const { data } = (await result.json()) as {
    data: { nodes: (ProductNode | null)[] };
  };

  // nodes() keeps the core's order (best first). A deleted product comes back as null;
  // drafts and archived products are dropped, as a shopper can't open them.
  // (Not onlineStoreUrl: Shopify returns null for it while the store has a password page.)
  const products: RecommendedProduct[] = data.nodes
    .filter((p): p is ProductNode => !!p && p.status === "ACTIVE")
    .slice(0, PRODUCTS_SHOWN)
    .map((p) => ({
      title: p.title,
      // Relative, so the link stays on the shop's own domain.
      url: `/products/${p.handle}`,
      image: p.featuredImage?.url ?? null,
      imageAlt: p.featuredImage?.altText ?? p.title,
      price: p.priceRangeV2.minVariantPrice,
    }));

  return Response.json({ products });
};
