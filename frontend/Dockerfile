# Build from the repository root: docker build -f frontend/Dockerfile .
FROM node:24-alpine AS deps
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

FROM node:24-alpine AS build
WORKDIR /app
COPY --from=deps /app/frontend/node_modules frontend/node_modules
COPY frontend frontend
# The Benchmarks page reads these at build time.
COPY evaluation/results/*.json evaluation/results/
# Public variables are inlined into the client bundle when it is built.
ARG NEXT_PUBLIC_API_URL=http://localhost:7860
ARG NEXT_PUBLIC_SITE_URL=http://localhost:3000
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL \
    NEXT_PUBLIC_SITE_URL=$NEXT_PUBLIC_SITE_URL \
    NEXT_TELEMETRY_DISABLED=1 \
    NEXT_OUTPUT=standalone
WORKDIR /app/frontend
RUN npm run build

FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0
COPY --from=build --chown=node /app/frontend/.next/standalone ./
COPY --from=build --chown=node /app/frontend/.next/static ./.next/static
COPY --from=build --chown=node /app/frontend/public ./public
USER node
EXPOSE 3000
CMD ["node", "server.js"]
