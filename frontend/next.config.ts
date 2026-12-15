import path from "node:path";

import type { NextConfig } from "next";
import createNextIntlPlugin from "next-intl/plugin";

const withNextIntl = createNextIntlPlugin("./src/i18n/request.ts");

const nextConfig: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  // The Docker image runs the standalone server; a plain build does not need it.
  output: process.env.NEXT_OUTPUT === "standalone" ? "standalone" : undefined,
  // Keep the standalone server at the root of its folder although Benchmarks
  // import ../evaluation/results from outside this package.
  outputFileTracingRoot: path.join(__dirname),
};

export default withNextIntl(nextConfig);
