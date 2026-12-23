import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Trip planner",
    short_name: "Trip planner",
    description: "Plan a trip. Flights, hotels, cars, restaurants, and bars.",
    start_url: "/",
    display: "standalone",
    background_color: "#fcf1de",
    theme_color: "#1a9fff",
    icons: [
      {
        src: "/icon-192.png",
        sizes: "192x192",
        type: "image/png",
      },
      {
        src: "/icon-512.png",
        sizes: "512x512",
        type: "image/png",
      },
    ],
  };
}
