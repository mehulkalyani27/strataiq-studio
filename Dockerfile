FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl xz-utils ca-certificates libgl1 libxi6 libxrender1 libxkbcommon0 libsm6 libxxf86vm1 \
    && rm -rf /var/lib/apt/lists/*

ARG BLENDER_VERSION=4.2.3
RUN curl -fsSL https://download.blender.org/release/Blender4.2/blender-${BLENDER_VERSION}-linux-x64.tar.xz \
      | tar -xJ -C /opt && ln -s /opt/blender-${BLENDER_VERSION}-linux-x64/blender /usr/local/bin/blender

RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g @gltf-transform/cli \
    && rm -rf /var/lib/apt/lists/*

ARG KTX_VERSION=4.3.2
RUN curl -fsSL -o /tmp/ktx.deb https://github.com/KhronosGroup/KTX-Software/releases/download/v${KTX_VERSION}/KTX-Software-${KTX_VERSION}-Linux-x86_64.deb \
    && apt-get update && apt-get install -y /tmp/ktx.deb && rm /tmp/ktx.deb

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY contracts ./contracts
RUN pip install --no-cache-dir .

ENTRYPOINT ["strataiq-studio"]
CMD ["--help"]
