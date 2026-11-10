FROM gcc:14.2.0-bookworm@sha256:82549aa8f90ada3236a8be70c74543132a76662ef33f0c3271ed802b81584a82 AS build
WORKDIR /build
COPY src/ ./src/
RUN g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -static-libstdc++ -static-libgcc src/main.cpp src/sql.cpp src/storage.cpp src/protocol.cpp -o minivectordb

FROM debian:bookworm-slim@sha256:c67e92c8099ba22853ab4cfda7cfb494d253d6012ca82dee98ba8976772af018
WORKDIR /app
COPY --from=build /build/minivectordb /app/minivectordb
RUN mkdir -p /data
# The default data directory comes from the environment, not from CMD, so that
# overriding CMD (for example with only --mode ann) still uses the /data volume.
# Precedence: --data-dir argument > MVD_DATA_DIR > ./data.
ENV MVD_DATA_DIR=/data
ENTRYPOINT ["/app/minivectordb"]
