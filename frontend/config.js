/**
 * Runtime API endpoint configuration.
 *
 * - For local all-in-one mode (http://127.0.0.1:8000): leave API_BASE_URL as "".
 * - For Cloudflare Pages + Render/Railway split deployment:
 *     Set API_BASE_URL to your deployed backend URL (NO trailing slash), e.g.:
 *     API_BASE_URL: "https://signature-verification-api.onrender.com"
 */
window.APP_CONFIG = {
  API_BASE_URL: "",
};
