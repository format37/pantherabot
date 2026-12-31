FROM python:3.13-slim

RUN useradd -m appuser

# Fonts for resvg, which turns SVG into PNG in the sandbox: DejaVu covers
# Latin, Cyrillic and Georgian. resvg finds no generic family by itself, so the
# call names them (TOOL_INSTRUCTIONS in panthera.py).
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /server
COPY requirements.txt /server
RUN pip3 install -r requirements.txt --no-cache-dir
COPY panthera.py /server
COPY server.py /server
COPY tools_cli.py /server
COPY memory.py /server
COPY llm.py /server
COPY bot_tools.py /server
COPY edits.py /server
COPY research.py /server
COPY kindle.py /server
COPY exec_service.py /server
RUN chown -R appuser:appuser /server

# No setcap here: appuser reads Telegram's root-owned photo dirs through an ACL
# on the host (see README), so the container needs no capability and can run
# with no-new-privileges.

USER appuser
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "4221"]
