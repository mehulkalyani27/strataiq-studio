FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY contracts ./contracts
RUN pip install --no-cache-dir .

ENTRYPOINT ["strataiq-studio"]
CMD ["--help"]
