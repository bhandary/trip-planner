/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "standalone",
  // `make ui` documents http://127.0.0.1:3000. Next allows localhost and the
  // bind hostname only, so that host never hydrates unless it is listed.
  allowedDevOrigins: ["127.0.0.1"],
  env: {
    NEXT_PUBLIC_API_URL: process.env.NEXT_PUBLIC_API_URL || "http://localhost:2024",
    NEXT_PUBLIC_ASSISTANT_ID: process.env.NEXT_PUBLIC_ASSISTANT_ID || "trip_planner",
  },
  experimental: {
    serverActions: {
      bodySizeLimit: "10mb",
    },
  },
};

export default nextConfig;
