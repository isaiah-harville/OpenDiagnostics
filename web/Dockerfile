FROM node:22.23.5-alpine3.23@sha256:6868d4695b947ee120bffaa463fecd68cde370d7bfec92955e7c8ac576b4f475 AS build
WORKDIR /app
COPY package.json package-lock.json .npmrc ./
RUN npm ci
COPY . .
RUN npm run check
# SvelteKit validates src/env.ts while it analyses the build. The real API_URL is read at runtime.
RUN API_URL=http://build.invalid npm run build \
  && npm prune --omit=dev

FROM node:22.23.5-alpine3.23@sha256:6868d4695b947ee120bffaa463fecd68cde370d7bfec92955e7c8ac576b4f475
WORKDIR /app
ENV NODE_ENV=production \
    PORT=3000 \
    PAPERS_DIR=/app/papers \
    MODELS_DIR=/app/models \
    BODY_SIZE_LIMIT=96M
RUN addgroup -g 10001 -S app && adduser -u 10001 -S -G app -H app
COPY --from=build --chown=10001:10001 /app/build ./build
COPY --from=build --chown=10001:10001 /app/node_modules ./node_modules
COPY --from=build --chown=10001:10001 /app/package.json ./package.json
# The repository's papers/ folder, passed as a named build context:
#   docker build --build-context papers=../papers .
COPY --from=papers --chown=10001:10001 . ./papers
# Each model project's method.yaml and baselines.yaml, and references.yaml, for /papers. CI
# stages just those files from the repository's models/ folder:
#   docker build --build-context models=<staged folder> .
COPY --from=models --chown=10001:10001 . ./models
USER 10001:10001
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=3s CMD wget -q -O /dev/null http://127.0.0.1:3000/healthz || exit 1
CMD ["node", "build"]
