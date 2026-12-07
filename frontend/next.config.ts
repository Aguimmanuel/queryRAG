import type { NextConfig } from "next";

const isProductionBuild = process.env.NODE_ENV === "production";
// This target is used only by the Next.js dev server; browser code stays relative.
const localBackendOrigin = "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  devIndicators: false,
  ...(isProductionBuild
    ? { output: "export" as const, trailingSlash: true }
    : {
        // The browser always requests /api on its own origin. In `next dev`,
        // Next proxies that path to FastAPI; production is a static export.
        async rewrites() {
          return [
            {
              source: "/api/:path*",
              destination: `${localBackendOrigin}/api/:path*`,
            },
          ];
        },
      }),
  allowedDevOrigins: ["*.e2b.app"],
  agentRules: false,
  experimental: { agentUpgrade: false },
};

export default nextConfig;
