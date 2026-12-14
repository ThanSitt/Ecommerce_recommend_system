<?php

if (!defined('ABSPATH')) exit;

const YT_COOKIE = 'yt_anon_id';

/* ---------------------------------------------------------------
 * Settings page: Settings -> Your Tracker (core URL + store API key)
 * ------------------------------------------------------------- */
add_action('admin_menu', function () {
    add_options_page('Your Tracker', 'Your Tracker', 'manage_options', 'yt-settings', 'yt_settings_page');
});

add_action('admin_init', function () {
    register_setting('yt_settings', 'yt_core_url', ['sanitize_callback' => 'esc_url_raw']);
    register_setting('yt_settings', 'yt_api_key', ['sanitize_callback' => 'sanitize_text_field']);
});

function yt_settings_page(): void {
    ?>
    <div class="wrap">
      <h1>Your Tracker</h1>
      <form method="post" action="options.php">
        <?php settings_fields('yt_settings'); ?>
        <table class="form-table">
          <tr>
            <th><label for="yt_core_url">Core API URL</label></th>
            <td><input type="url" id="yt_core_url" name="yt_core_url" class="regular-text"
                 value="<?php echo esc_attr(get_option('yt_core_url')); ?>"
                 placeholder="https://your-ngrok-url"></td>
          </tr>
          <tr>
            <th><label for="yt_api_key">Store API key</label></th>
            <td><input type="password" id="yt_api_key" name="yt_api_key" class="regular-text"
                 value="<?php echo esc_attr(get_option('yt_api_key')); ?>"></td>
          </tr>
        </table>
        <?php submit_button(); ?>
      </form>
    </div>
    <?php
}

/* ---------------------------------------------------------------
 * Helpers
 * ------------------------------------------------------------- */

/** The browser's anonymous id, from the cookie tracker.js sets. */
function yt_anon_id(): ?string {
    $id = $_COOKIE[YT_COOKIE] ?? '';
    return preg_match('/^[A-Za-z0-9-]{8,64}$/', $id) ? $id : null;
}

/** One event in the core's contract format. */
function yt_event(string $type, string $user_id, int $product_id, ?string $event_id = null, ?string $order_id = null): array {
    $event = [
        'event_id'   => $event_id ?? wp_generate_uuid4(),
        'user_id'    => $user_id,
        'item_id'    => (string) $product_id,
        'event_type' => $type,
        'timestamp'  => gmdate('c'), // UTC, e.g. 2026-11-18T10:00:00+00:00
    ];
    if ($order_id !== null) {
        $event['order_id'] = $order_id;
    }
    return $event;
}

/** POST events to the core with this store's key. Returns true on success. */
function yt_send(array $events): bool {
    $base = rtrim((string) get_option('yt_core_url'), '/');
    $key  = (string) get_option('yt_api_key');
    if (!$events) return false;
    if (!$base || !$key) {
        error_log('[yt] Core API URL or store API key is empty (Settings -> Your Tracker); event(s) not sent');
        return false;
    }

    $response = wp_remote_post($base . '/v1/events', [
        'headers' => [
            'Content-Type'  => 'application/json',
            'Authorization' => 'Bearer ' . $key,
        ],
        'body'    => wp_json_encode(array_values($events)),
        'timeout' => 3,
    ]);

    if (is_wp_error($response)) {
        error_log('[yt] could not reach core, ' . count($events) . ' event(s) lost: ' . $response->get_error_message());
        return false;
    }
    $code = wp_remote_retrieve_response_code($response);
    if ($code < 200 || $code >= 300) {
        error_log('[yt] core rejected ' . count($events) . " event(s): $code " . wp_remote_retrieve_body($response));
        return false;
    }
    error_log('[yt] core accepted ' . count($events) . ' event(s)');
    return true;
}

/** Ask the core for products similar to this one. Returns product ids, or [] on any problem. */
function yt_recommendations(int $product_id, int $n = 4): array {
    $base = rtrim((string) get_option('yt_core_url'), '/');
    $key  = (string) get_option('yt_api_key');
    if (!$base || !$key) return [];

    $url = add_query_arg(['item_id' => $product_id, 'n' => $n], $base . '/v1/recommendations');
    // Short timeout: this runs while the product page loads. A slow or offline core
    // must cost the page its recommendations, never the page itself.
    $response = wp_remote_get($url, [
        'headers' => ['Authorization' => 'Bearer ' . $key],
        'timeout' => 2,
    ]);

    if (is_wp_error($response)) {
        error_log('[yt] could not reach core for recommendations: ' . $response->get_error_message());
        return [];
    }
    $code = wp_remote_retrieve_response_code($response);
    if ($code !== 200) {
        error_log("[yt] core refused recommendations: $code " . wp_remote_retrieve_body($response));
        return [];
    }
    $body = json_decode(wp_remote_retrieve_body($response), true);
    // The core returns ids as strings ("123"); WooCommerce product ids are numbers.
    return array_map('intval', $body['items'] ?? []);
}

/* ---------------------------------------------------------------
 * 1. Views: tracker.js -> this site's REST endpoint -> core.
 *    The browser never talks to the core, so the key stays here.
 * ------------------------------------------------------------- */
add_action('wp_enqueue_scripts', function () {
    wp_enqueue_script('yt-tracker', plugin_dir_url(__FILE__) . 'tracker.js', [], '0.3.0', true);
    wp_localize_script('yt-tracker', 'YT_CONFIG', [
        'viewUrl'   => rest_url('yt/v1/view'),
        'cookie'    => YT_COOKIE,
        'productId' => is_product() ? get_queried_object_id() : '',
    ]);
});

add_action('rest_api_init', function () {
    register_rest_route('yt/v1', '/view', [
        'methods'             => 'POST',
        'permission_callback' => '__return_true', // public on purpose: browsers call it
        'callback'            => function (WP_REST_Request $request) {
            $product_id = (int) $request->get_param('product_id');
            $user_id    = yt_anon_id();
            // Ignore requests without a cookie or for things that aren't products.
            if (!$user_id || get_post_type($product_id) !== 'product') {
                return ['status' => 'ignored'];
            }
            yt_send([yt_event('view', $user_id, $product_id)]);
            return ['status' => 'received'];
        },
    ]);
});

/* ---------------------------------------------------------------
 * 2. Cart: fires for the classic cart and the block cart.
 *    $product_id is the parent product, also for variations.
 * ------------------------------------------------------------- */
add_action('woocommerce_add_to_cart', function ($cart_item_key, $product_id) {
    $user_id = yt_anon_id();
    if ($user_id) {
        yt_send([yt_event('cart', $user_id, (int) $product_id)]);
    }
}, 10, 2);

/* ---------------------------------------------------------------
 * 3a. Checkout: save the browser's id on the order while the
 *     shopper's browser (and its cookie) is still in the request.
 * ------------------------------------------------------------- */
function yt_stamp_order(WC_Order $order, bool $save): void {
    $anon = yt_anon_id();
    if ($anon && !$order->get_meta('_yt_anon_id')) {
        $order->update_meta_data('_yt_anon_id', $anon);
        if ($save) $order->save();
    }
}

// Classic checkout: runs before WooCommerce saves the new order.
add_action('woocommerce_checkout_create_order', function ($order) {
    yt_stamp_order($order, false);
});

// Block checkout.
add_action('woocommerce_store_api_checkout_update_order_meta', function ($order) {
    yt_stamp_order($order, true);
});

/* ---------------------------------------------------------------
 * 3b. Purchase: sent once the order is placed successfully
 *     (on-hold for cheque/bank transfer, processing when paid).
 *     Pending and failed orders are not purchases.
 *     The id comes from the order, not the cookie: this can also
 *     run without the shopper's browser (e.g. a payment callback).
 * ------------------------------------------------------------- */
add_action('woocommerce_order_status_changed', function ($order_id, $old_status, $new_status, $order) {
    if (!in_array($new_status, ['on-hold', 'processing', 'completed'], true)) return;
    if ($order->get_meta('_yt_purchase_sent')) return; // send once

    $user_id = $order->get_meta('_yt_anon_id');
    if (!$user_id) return; // e.g. an order created by hand in the admin

    $events = [];
    foreach ($order->get_items() as $item) {
        $product_id = $item->get_product_id(); // parent product, also for variations
        if (!$product_id) continue;
        $line = $item->get_variation_id() ?: $product_id;
        $events[] = yt_event('purchase', $user_id, $product_id, "purchase:{$order_id}:{$line}", (string) $order_id);
    }

    // Marked only on success, so a later status change retries a failed send.
    if (yt_send($events)) {
        $order->update_meta_data('_yt_purchase_sent', 1);
        $order->save();
    }
}, 10, 4);

/* ---------------------------------------------------------------
 * 4. Recommendations: under the product, ask the core which
 *    products are similar, then show those that exist and are
 *    visible in this store. Priority 25: after the description
 *    tabs (10) and WooCommerce's own related products (20).
 * ------------------------------------------------------------- */
add_action('woocommerce_after_single_product_summary', 'yt_show_recommendations', 25);

function yt_show_recommendations(): void {
    $product_id = get_queried_object_id();
    if (!$product_id || get_post_type($product_id) !== 'product') return;

    $ids = yt_recommendations($product_id, 4);
    error_log("[yt] recommendations for product $product_id: " . ($ids ? implode(', ', $ids) : 'none'));

    // The core only knows ids. Keep the ones that are still real, visible products here,
    // in the order the core ranked them.
    $products = [];
    foreach ($ids as $id) {
        $product = wc_get_product($id);
        if ($product && $product->is_visible() && $id !== $product_id) {
            $products[] = $product;
        }
    }
    if (!$products) return;

    // Same markup as WooCommerce's related products, so the theme styles it the same way.
    echo '<section class="yt-recommendations related products">';
    echo '<h2>' . esc_html__('You may also like', 'yt') . '</h2>';
    woocommerce_product_loop_start();
    foreach ($products as $product) {
        $post_object = get_post($product->get_id());
        setup_postdata($GLOBALS['post'] =& $post_object);
        wc_get_template_part('content', 'product');
    }
    woocommerce_product_loop_end();
    wp_reset_postdata();
    echo '</section>';
}
