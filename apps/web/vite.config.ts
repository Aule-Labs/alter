import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "/alter-ai/",
  plugins: [react()],
  build: {
    target: "es2022",
    cssCodeSplit: true,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/react")) return "react";
          if (id.includes("packages/webgpu")) return "browser-engine";
          if (id.includes("packages/shared")) return "contracts";
        },
      },
    },
  },
});
