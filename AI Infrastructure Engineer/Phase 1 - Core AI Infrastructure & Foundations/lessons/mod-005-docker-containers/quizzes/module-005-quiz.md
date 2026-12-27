# Module 005: Docker & Containerization - Interview Prep

## Quiz Overview

**Total Questions**: 30
**Passing Score**: 80% (24/30 correct)
**Time Limit**: 60 minutes
**Question Types**: Interviewer-style scenarios, debugging rounds, design trade-offs

Every question below is phrased the way an interviewer asks it. Pick an option to see the answer, then read **What a strong answer says** and **Likely follow-up**. In a real interview there are no options: practise saying the strong answer out loud before you click.

**Rounds Covered**:
- Round 1: Fundamentals screen (phone screen / first technical round)
- Round 2: Dockerfile & image-build deep dive
- Round 3: Debugging a broken container (live troubleshooting)
- Round 4: Networking, Compose & storage
- Round 5: Production, security & ML serving (system design round)

---

## What Real Docker Interviews Look Like

These are summarised from candidate write-ups and interview-prep sources (linked under **Sources** at the end). They are anecdotal, but the same themes come up again and again.

**DevOps engineer, 1+ years (Microland, reported on Naukri, 2021).** One round was mostly Docker and Kubernetes. The candidate was asked about Docker Compose, the container lifecycle and Linux namespaces: the "what actually *is* a container" question.

**DevOps / Linux round (Siemens, reported on Naukri, 2020).** The round opened with general DevOps questions, then moved to Docker and Linux: what a registry is and what Docker's main components are (client, daemon, images, containers, registry).

**DevOps engineer, 1-2 years (candidate question list on Scribd).** Image vs container, how to persist data, Docker Compose, and a hands-on task: *write a Dockerfile for a Node app*. Expect to write one from memory.

**MLOps engineer (PracHub / NerdLevelTech MLOps prep).** The ML flavour of the Docker round: *"Your model-serving image is huge and slow to build. Optimise it, explain container fundamentals, and wire it into CI/CD."* Interviewers want multi-stage builds, slim bases, layer ordering and a `.dockerignore`.

**Scenario rounds (KodeKloud scenario prep, Medium, DEV).** The classics: *"Why is your Docker image 2 GB?"*, *"A container keeps crashing, how do you debug it?"*, *"CMD vs ENTRYPOINT?"* and *"When would you not use Docker?"*. One DEV guide's advice: tie every answer to something you actually built ("I containerised the model API and deployed it to EKS").

### Patterns to prepare for
1. **"Explain it like you'd explain it to a teammate."** Image vs container, layers, namespaces and cgroups. A crisp 30-second answer beats a long one.
2. **"Here's a bad Dockerfile, fix it."** Usually a fat base image, `COPY . .` before `pip install`, running as root, and secrets in `ENV`.
3. **"It works on my machine but not in the container."** Live debugging: `docker logs`, `docker inspect`, exit codes, `docker exec`.
4. **"Make it production-ready."** Non-root user, health checks, resource limits, log rotation, image scanning, graceful shutdown.
5. **The ML twist.** CUDA base images, model weights (bake into the image or mount?), image size and cold-start time.

---

## Round 1: Fundamentals Screen

### Question 1
**Interviewer:** "In one or two sentences, what's the difference between an image and a container?"

A) An image is a running program with its own memory; a container is the read-only file on disk that the program was started from
B) An image is a read-only, layered template; a container is a running instance of it with a thin writable layer on top
C) They're the same thing with different names
D) Images are for development, containers are for production

**Answer**: B

**What a strong answer says:** An image is an immutable stack of filesystem layers plus metadata (entrypoint, env, ports). A container is that image plus a copy-on-write layer, running as an isolated process. Compare it to a class (image) and an object (container): you can run many containers from one image.

**Likely follow-up:** "So what happens to that writable layer when the container is deleted?" (See the next question.)

---

### Question 2
**Interviewer:** "A data scientist ran a training job in a container, then ran `docker rm` on it. Where did their checkpoints go?"

A) Docker backs them up automatically
B) They're still on the host in the image
C) They're gone, unless they were written to a volume or bind mount
D) They move to the next container that you start from the same image

**Answer**: C

**What a strong answer says:** Everything written to the container's writable layer is deleted with the container. Outputs that must outlive the container (checkpoints, datasets, DB files) belong on a named volume, a bind mount or object storage such as S3.

**Likely follow-up:** "Volume or bind mount for checkpoints on a shared training box? Why?"

---

### Question 3
**Interviewer:** "Containers vs VMs: what does a container actually use from the host, and how is it isolated?"

A) Each container runs its own kernel, like a VM
B) Containers share the host kernel; isolation comes from Linux namespaces (PID, network, mount and so on) and resource limits from cgroups
C) A hypervisor gives each container its own small virtual machine, and cgroups decide how the hypervisor shares the CPU and memory between them
D) Containers have no isolation; they're just folders

**Answer**: B

**What a strong answer says:** Containers are ordinary processes. **Namespaces** limit what a process can *see* (its own PID tree, network stack, mounts and hostname). **cgroups** limit what it can *use* (CPU, memory, I/O). Because the kernel is shared, containers start in milliseconds and are light, but they isolate less strongly than a VM.

**Likely follow-up:** "Then can a Linux container run on a Windows or macOS host?" (Yes, but only inside a Linux VM, which is what Docker Desktop provides.)

---

### Question 4
**Interviewer:** "Start nginx in the background so I can hit it on port 8080 on my laptop."

A) `docker run -p 8080:80 nginx`
B) `docker run -d -p 80:8080 nginx`
C) `docker run -d -p 8080:80 nginx`
D) `docker run --detach --port 8080:80 nginx`

**Answer**: C

**What a strong answer says:** `-d` runs it detached. `-p HOST:CONTAINER`, so 8080 on the host forwards to 80 inside the container, where nginx listens. `-p 80:8080` is the classic mix-up: it maps the ports the wrong way round.

**Likely follow-up:** "How would you make it reachable only from this machine, not the network?" (`-p 127.0.0.1:8080:80`)

---

### Question 5
**Interviewer:** "A container is running but misbehaving. How do you get a shell inside it without restarting it?"

A) `docker exec -it <container> sh`
B) `docker start -i <container> --command sh`
C) `docker run -it <image> sh`
D) `docker attach <container>`

**Answer**: A

**What a strong answer says:** `docker exec` starts a *new* process inside the running container's namespaces. `docker run` would create a brand-new container, so you'd be debugging the wrong thing. `attach` connects to the main process's stdio, and pressing Ctrl-C there can kill it. Mention that `-it` means interactive plus a TTY, and that distroless images have no shell (use `docker debug` or an ephemeral debug container instead).

**Likely follow-up:** "The image has no shell at all. Now what?"

---

### Question 6
**Interviewer:** "Two containers on Docker's *default* bridge network try to reach each other by container name. Does it work?"

A) Yes, Docker's DNS resolves names on every network
B) No: the default bridge has no embedded DNS; you need a user-defined network
C) Only if both containers publish the same port on the host with `-p`, so they can find each other
D) Only in host network mode

**Answer**: B

**What a strong answer says:** Only **user-defined** networks (and Compose's default project network) get Docker's embedded DNS server at `127.0.0.11`. On the legacy default `bridge` you'd be stuck with IPs or the deprecated `--link`. The fix is `docker network create app-net`, then run both containers with `--network app-net`.

**Likely follow-up:** "Do they need `-p` to talk to each other on that network?" (No, `-p` only publishes to the host.)

---

## Round 2: Dockerfile & Image-Build Deep Dive

### Question 7
**Interviewer:** "Here's the Dockerfile. Every code change triggers a 6-minute `pip install`. Why?"

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "serve.py"]
```

A) `python:3.11-slim` doesn't support layer caching
B) `COPY . .` comes before `pip install`, so any source change invalidates the cache for the install layer
C) `WORKDIR` creates a new empty folder on every build, which throws away the cache of every layer below it
D) `CMD` should come before `RUN`

**Answer**: B

**What a strong answer says:** Each instruction is a cache key. Once one layer changes, every layer after it rebuilds. Copy the thing that changes rarely first:

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
```

Then code edits only rebuild the last layer. Add a `.dockerignore` too, so `.git`, `data/` and `venv/` don't bust the cache or bloat the build context.

**Likely follow-up:** "How would you share that cache across CI runners?" (BuildKit cache mounts `--mount=type=cache`, or `--cache-from` with a registry cache.)

---

### Question 8
**Interviewer:** "Why is your model-serving image 2 GB, and how do you get it down?" *(a real scenario-round question)*

A) Switch to `latest` tags
B) Use a multi-stage build: compile and install in a builder stage, then copy only the runtime artifacts into a slim final stage
C) Run `docker image prune` before pushing
D) Join every command into one `RUN` with `&&`, so the compilers and build tools are removed from the image history by Docker automatically

**Answer**: B

**What a strong answer says:** Name the usual culprits: a full base image (`python:3.11` vs `-slim`), compilers and `-dev` headers left in, pip and apt caches, test data or `.git` in the build context, and the model weights. Fixes: a multi-stage build (`COPY --from=builder /opt/venv /opt/venv`), a slim base, `--no-cache-dir`, cleaning apt lists in the *same* `RUN`, a `.dockerignore`, and dropping unused dependencies. Prove it with `docker history` or the `dive` tool. In one public Kubeflow case study, most of a 3.17 GB → 354 MB cut came from removing dependencies, not from multi-stage alone, so measure before you guess.

**Likely follow-up:** "Would you bake a 4 GB model checkpoint into the image?" (Trade-off: an immutable, versioned image vs huge pulls and slow cold starts. The common answer is to pull weights from object storage or a volume at startup, keyed by model version.)

---

### Question 9
**Interviewer:** "What's wrong with this line?"

```dockerfile
RUN apt-get update
RUN apt-get install -y build-essential
```

A) Nothing, it's the recommended pattern
B) Separate `RUN`s mean the cached `apt-get update` layer can go stale, and the apt lists stay in the image; combine them and clean up in one `RUN`
C) `apt-get` doesn't work in Docker
D) Packages should be installed after the container starts

**Answer**: B

**What a strong answer says:** Use `RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*`. Deleting files in a *later* layer doesn't shrink the image, because the bytes still sit in the earlier layer. In a multi-stage build, `build-essential` belongs only in the builder stage.

**Likely follow-up:** "If I `rm` a file in a later layer, does the image get smaller?" (No.)

---

### Question 10
**Interviewer:** "CMD vs ENTRYPOINT. When do you use each?"

A) No difference
B) ENTRYPOINT sets the executable; CMD supplies default arguments that are easy to override at `docker run`
C) CMD is for development, ENTRYPOINT for production
D) ENTRYPOINT is deprecated

**Answer**: B

**What a strong answer says:** `ENTRYPOINT ["python", "serve.py"]` plus `CMD ["--port", "8080"]` gives `python serve.py --port 8080`, and `docker run img --port 9000` overrides only the CMD part. Use exec (JSON) form for both. Shell form runs your app under `/bin/sh -c`, so the shell becomes PID 1 and SIGTERM may never reach your app.

**Likely follow-up:** "How do you override the ENTRYPOINT itself?" (`docker run --entrypoint sh img`)

---

### Question 11
**Interviewer:** "COPY vs ADD: which do you reach for and why?"

A) They're identical
B) COPY by default; ADD only when you specifically want its extras (auto-extracting a local tar, or fetching a URL)
C) ADD by default, because it does everything COPY does and also keeps the file permissions; COPY is only meant for single files
D) COPY only works with URLs

**Answer**: B

**What a strong answer says:** COPY does one predictable thing. ADD's magic (silently untarring archives, remote fetches) surprises reviewers. For remote files, prefer `RUN curl ... && sha256sum -c` so you can verify a checksum.

**Likely follow-up:** "How do you get a private pip token into the build without leaking it into a layer?" (BuildKit `RUN --mount=type=secret,id=pip_token ...`, never `ARG` or `ENV`.)

---

### Question 12
**Interviewer:** "ARG vs ENV. Can I pass my AWS key in with `--build-arg`?"

A) ARG is build-time only, ENV persists into the running container; and no, build args are visible in `docker history`, so secrets don't go there
B) ARG and ENV are the same
C) ARG is runtime, ENV is build-time
D) Yes, build args are encrypted

**Answer**: A

**What a strong answer says:** `ARG` exists only while the image builds. `ENV` is baked into the image and the container. Both can leak, through `docker history` and `docker inspect`. Use build secrets (`--secret`) at build time, and runtime injection (env from a secret manager, Kubernetes Secrets, Docker secrets) at run time.

**Likely follow-up:** "How would you check whether an image someone handed you has secrets baked in?"

---

### Question 13
**Interviewer:** "Which base image would you pick for a production Python ML service, and why not Alpine?"

A) `python:3.11`, because it has everything
B) `python:3.11-slim`: Debian/glibc, so manylinux wheels (numpy, torch) install as prebuilt binaries
C) `python:3.11-alpine`: the smallest base image, so builds are faster and all wheels install the same way
D) `ubuntu:latest` with Python installed

**Answer**: B

**What a strong answer says:** Alpine uses musl libc, so many scientific wheels fall back to compiling from source. That makes builds slow and fragile, and the final image is often *bigger*. Slim is the default. For GPUs, start from an `nvidia/cuda:*-runtime` image (not `-devel`) in the final stage, and pin exact tags or digests, never `latest`.

**Likely follow-up:** "When would you choose distroless?"

---

## Round 3: Debugging a Broken Container

### Question 14
**Interviewer:** "I run `docker run -d ubuntu` and it shows `Exited (0)` a second later. Bug?"

A) Yes, the image is corrupt
B) No: a container lives only as long as its PID 1; ubuntu's default `bash` sees no TTY and exits immediately
C) No: Docker stops containers that have been idle for a while, to save memory, unless you pass `--restart always`
D) It needs `--restart always`

**Answer**: B

**What a strong answer says:** The main process *is* the container. When it exits, the container stops. Long-running services need a foreground process (`uvicorn ...`, not a script that daemonises itself and returns). Exit code 0 means it finished cleanly. Tell this apart from a crash by checking `docker ps -a` and `docker inspect -f '{{.State.ExitCode}}'`.

**Likely follow-up:** "What do exit codes 137 and 139 mean?"

---

### Question 15
**Interviewer:** "Your inference container keeps restarting with exit code 137. Walk me through it."

A) 137 means a syntax error in the code
B) 137 = 128 + 9 (SIGKILL). Most often the kernel OOM-killed it for exceeding its memory limit, or it ignored SIGTERM and got killed after the stop timeout
C) 137 means the port is already in use
D) 137 means the image is missing

**Answer**: B

**What a strong answer says:** Check `docker inspect -f '{{.State.OOMKilled}}' <c>` and `docker stats`. If it was OOM-killed, the model plus batch size doesn't fit the `--memory` limit: raise the limit, shrink the batch or quantise the model. If `OOMKilled` is false, it was probably a slow shutdown: PID 1 ignored SIGTERM. Then `docker logs --tail 100` to see what it was doing just before.

**Likely follow-up:** "Then how do you make shutdown graceful?" (See the next question.)

---

### Question 16
**Interviewer:** "`docker stop` on your API always takes the full 10 seconds and in-flight requests get dropped. Why?"

A) Docker always waits 10 seconds
B) The app runs as PID 1 under a shell (shell-form CMD) or has no SIGTERM handler; PID 1 doesn't get default signal handling, so the signal is ignored until SIGKILL
C) The network is slow
D) The volume is still flushing

**Answer**: B

**What a strong answer says:** Use exec-form `CMD`. Have the app handle SIGTERM: stop accepting new requests, drain the in-flight ones, exit. Add a minimal init (`docker run --init` or `tini`) so signals are forwarded and zombie processes are reaped. Set `STOPSIGNAL` if the server expects a different signal, and tune `--stop-timeout` (or `terminationGracePeriodSeconds` in Kubernetes).

**Likely follow-up:** "Why does PID 1 behave differently from any other process?"

---

### Question 17
**Interviewer:** "The API works inside the container (`curl localhost:8000` via `exec` succeeds) but not from the host with `-p 8000:8000`. What's the most likely cause?"

A) Docker's port mapping is broken
B) The server is bound to `127.0.0.1` inside the container; it must listen on `0.0.0.0`
C) The host firewall blocks Docker's published ports until you add a rule for port 8000 yourself
D) You need `--network host`

**Answer**: B

**What a strong answer says:** Inside the container, `127.0.0.1` means the container's own loopback interface, which port forwarding can't reach. Run `uvicorn app:app --host 0.0.0.0`. Confirm the mapping with `docker port <c>`, and check the listener with `ss -lntp` inside the container.

**Likely follow-up:** "And if it's two containers that can't talk to each other?" (Shared user-defined network, service name as hostname, the *container* port, not the published one.)

---

### Question 18
**Interviewer:** "A container's using way more CPU than expected. Which command shows live resource usage?"

A) `docker info`
B) `docker stats`
C) `docker history`
D) `docker inspect`

**Answer**: B

**What a strong answer says:** `docker stats` gives live CPU, memory, network and block I/O per container. `docker top <c>` shows the processes inside. Then limit it: `--cpus=2 --memory=4g`. A strong ML-specific point: PyTorch and NumPy size their thread pools from the *host's* CPU count, not the cgroup limit, so set `OMP_NUM_THREADS` and `torch.set_num_threads` to match `--cpus`, or you'll get CPU throttling.

**Likely follow-up:** "How would you see GPU usage for a container?" (`nvidia-smi` on the host or in the container, run with `--gpus`.)

---

## Round 4: Networking, Compose & Storage

### Question 19
**Interviewer:** "Your API starts before Postgres is ready and crashes on boot. Fix it in Compose."

```yaml
services:
  api:
    depends_on:
      ?
```

A) `db: required`
B) `db: wait`
C) `db: { condition: service_healthy }`, with a `healthcheck` defined on `db`
D) `db: true`

**Answer**: C

**What a strong answer says:** Plain `depends_on` only orders *start-up*. It doesn't wait for readiness. Add `healthcheck: test: ["CMD-SHELL", "pg_isready -U postgres"]` to `db` and `condition: service_healthy` on `api`. Also say that the app should retry its DB connection anyway: in production (Kubernetes), nothing guarantees start order.

**Likely follow-up:** "Does Kubernetes have `depends_on`?" (No: readiness probes, init containers and retries.)

---

### Question 20
**Interviewer:** "In Compose, how does the `api` service find the `redis` service?"

A) By IP address: read it from `docker inspect` and write it into the api service's settings
B) By service name: `redis:6379` resolves on the project's default network
C) By container ID
D) By MAC address

**Answer**: B

**What a strong answer says:** Compose creates a `<project>_default` user-defined network and registers each service name in Docker's DNS. Use the *container* port, not the published one. Scaled services (`--scale worker=3`) get DNS round-robin under the same name.

**Likely follow-up:** "How would you isolate the DB so only the API can reach it?" (Separate `networks:`, frontend and backend, with only `api` attached to both.)

---

### Question 21
**Interviewer:** "You want Postgres reachable from your laptop for debugging, but not from the office network. How do you publish the port?"

A) `-p 5432:5432`
B) `-p 0.0.0.0:5432:5432`
C) `-p 127.0.0.1:5432:5432`
D) Don't publish it; use `--network host`

**Answer**: C

**What a strong answer says:** A bare `-p 5432:5432` binds to all interfaces. Also, Docker's iptables rules can bypass host firewalls such as `ufw`, which is a well-known way databases end up exposed to the internet. Bind to loopback, or don't publish at all and connect through a shared network.

**Likely follow-up:** "What does host networking give you, and what does it cost?" (No NAT overhead, but no port isolation and conflicts with host ports.)

---

### Question 22
**Interviewer:** "Named volume, bind mount, tmpfs: give me one real use for each."

A) Named = Postgres data in prod; bind mount = source code for hot reload in dev; tmpfs = scratch or secret files that should never hit disk
B) All three persist forever
C) Bind mounts = databases in production; named volumes = source code while developing; tmpfs = model checkpoints that must survive a restart
D) tmpfs for model checkpoints

**Answer**: A

**What a strong answer says:** **Named volumes** are managed by Docker, portable and the right place for databases. **Bind mounts** map a host path straight in, so they're great for dev, but they carry host UID/permission problems and tie you to the host layout. **tmpfs** lives in RAM and disappears when the container stops, which suits sensitive temp files or fast scratch space.

**Likely follow-up:** "You bind-mount a folder and the container gets `Permission denied`. Why?" (UID/GID mismatch between the host and the container user.)

---

### Question 23
**Interviewer:** "How would you back up a named volume?"

A) Copy straight out of `/var/lib/docker/volumes/`
B) `docker volume backup`
C) Run a throwaway container that mounts the volume and writes a tar archive to a bind-mounted host directory
D) `docker cp` on the volume

**Answer**: C

**What a strong answer says:** Run `docker run --rm -v pgdata:/data -v "$PWD":/backup alpine tar czf /backup/pgdata.tgz -C /data .`. For databases, a file-level copy of a *running* DB can be inconsistent: prefer the native tool (`pg_dump`), or stop the service first.

**Likely follow-up:** "`docker compose down` vs `down -v`: what's the difference?" (`-v` also deletes the named volumes, so your data goes with it.)

---

### Question 24
**Interviewer:** "True or false: after `docker rm` on a container, its named volume and data are still there."

A) True
B) False

**Answer**: A

**What a strong answer says:** Named volumes have their own lifecycle. They're removed only by `docker volume rm`, `docker volume prune`, `docker compose down -v` or `docker rm -v` (which removes *anonymous* volumes). The flip side is dangling volumes quietly filling the disk. `docker system df` shows them.

**Likely follow-up:** "The CI runner's disk is full of Docker data. What do you run?"

---

## Round 5: Production, Security & ML Serving

### Question 25
**Interviewer:** "A security reviewer flags your image. Name the first change you'd make."

A) Run as root inside the container, because the container already keeps root away from the host
B) Pin to `latest` so you always have patches
C) Run as a non-root user (`USER app`), so a container escape or RCE doesn't start with root
D) Disable health checks to shrink the attack surface

**Answer**: C

**What a strong answer says:** Create a user (`RUN useradd -r -u 10001 app`) and switch to it with `USER app`. Layer on more defences: `--read-only` root filesystem with a tmpfs for `/tmp`, `--cap-drop ALL`, `--security-opt no-new-privileges`, no Docker socket mounted, pinned image digests, and minimal or distroless bases.

**Likely follow-up:** "Why is mounting `/var/run/docker.sock` into a container dangerous?" (It's root on the host.)

---

### Question 26
**Interviewer:** "How do you catch vulnerable packages before an image ships?"

A) `docker lint`
B) `docker check`
C) Scan in CI with Trivy, Grype or Docker Scout, and fail the build on high or critical CVEs
D) `docker scan` (deprecated)

**Answer**: C

**What a strong answer says:** Scan in the pipeline, not by hand. Gate on severity, rebuild regularly so base-image patches get picked up, generate an SBOM, and sign images (cosign) so the cluster only runs what CI built.

**Likely follow-up:** "A CVE is in a package you don't even use. What do you do?" (Remove the package or use a smaller base, or document a risk-accepted ignore with an expiry date.)

---

### Question 27
**Interviewer:** "What's the difference between a Dockerfile `HEALTHCHECK` and a Kubernetes readiness probe?"

A) They're the same thing
B) `HEALTHCHECK` marks a container healthy or unhealthy for Docker and Compose; Kubernetes ignores it and uses its own liveness and readiness probes
C) `HEALTHCHECK` validates the Dockerfile
D) `HEALTHCHECK` tells Docker how much disk space and memory the container may use; Kubernetes reads the same setting and turns it into resource limits

**Answer**: B

**What a strong answer says:** Docker and Compose use `HEALTHCHECK` (and `depends_on: service_healthy` reads it). Kubernetes ignores it. For a model server, *readiness* should mean the model is loaded and warm, and *liveness* should be a cheap check that won't fail under load. Otherwise a slow model load gets the pod killed in a restart loop.

**Likely follow-up:** "Your model takes 90 seconds to load. Which probe settings matter?" (`startupProbe`, or `initialDelaySeconds` and `failureThreshold`.)

---

### Question 28
**Interviewer:** "Cap a container at 512 MB of RAM."

A) `docker run --memory 512m myapp`
B) `docker run --mem-limit 512 myapp`
C) `docker run --max-memory 512MB myapp`
D) `docker run -m 512m myapp`

**Answer**: A, D

**What a strong answer says:** `-m` is the short form of `--memory`, so both work. Pair it with `--cpus`. Explain what happens at the limit: the kernel OOM-kills the process (exit 137). For JVM or Python data loaders, make sure the app reads the cgroup limit, not the host's total RAM.

**Likely follow-up:** "What's the difference between a request and a limit in Kubernetes?"

---

### Question 29
**Interviewer:** "The disk on a long-running prod host filled up overnight. Docker is the culprit. What did we forget?"

A) Use the `none` logging driver
B) Log rotation: `json-file` with `max-size` and `max-file` (or ship logs to a central system)
C) Use the `console` driver
D) Keep the default `json-file` driver, and add a cron job inside the container that deletes old logs

**Answer**: B

**What a strong answer says:** The default `json-file` driver grows without limit. Set `--log-opt max-size=10m --log-opt max-file=3` (or the same in `daemon.json`), log to stdout, and ship logs to Loki, ELK or CloudWatch. Also check dangling images and volumes with `docker system df`.

**Likely follow-up:** "Why log to stdout rather than a file inside the container?"

---

### Question 30
**Interviewer:** "You're rolling out model v2. How do you limit the blast radius if it's worse than v1?"

A) Recreate: stop v1, start v2
B) Rolling update with no checks
C) Canary: send a small slice of traffic to v2, compare error rate, latency and model metrics, then ramp up or roll back
D) Blue-green with no monitoring

**Answer**: C

**What a strong answer says:** A canary limits the damage to a few percent of users. For models, also compare *prediction quality*, not just HTTP health: shadow traffic, or A/B on business metrics. Blue-green gives instant rollback but switches all traffic at once. Because each model version is an immutable image tag, rollback is just redeploying the previous tag.

**Likely follow-up:** "Where in the stack do you split the traffic?" (Load balancer or ingress weights, a service mesh, or a serving layer such as KServe or Seldon.)

---

## Scoring Guide

- **27-30 correct (90-100%)**: Interview-ready. Practise saying the strong answers out loud.
- **24-26 correct (80-87%)**: Passed. Rework the follow-ups you couldn't answer.
- **20-23 correct (67-77%)**: Close. Redo the build lab, then retake.
- **Below 20 (<67%)**: Review the lectures and Build Lab before retaking.

## Topics to Review by Round

- **Round 1 (Fundamentals)**: Lecture 01 (Docker Fundamentals)
- **Round 2 (Dockerfiles)**: Lecture 02 (Dockerfiles), Build Lab 02
- **Round 3 (Debugging)**: Lecture 05 (Best Practices); practise with `docker logs`, `inspect` and `exec`
- **Round 4 (Networking/Compose/Storage)**: Lectures 03-04
- **Round 5 (Production)**: Lecture 05 (Best Practices)

---

## Sources

Candidate experiences and scenario questions above are summarised from:

- [Microland interview experience (Naukri Code360)](https://www.naukri.com/code360/interview-experiences/microland/microland-interview-experience-nov-2021-exp-0-2-years-1760)
- [Siemens interview experience (Naukri Code360)](https://www.naukri.com/code360/interview-experiences/siemens/siemens-interview-experience-sep-2020-exp-0-2-years-1441)
- [DevOps experienced interview questions (Scribd)](https://www.scribd.com/document/397228234/Devops-Exp-Interview-Questions)
- [Docker optimization, container fundamentals and CI/CD for an ML model service (PracHub)](https://prachub.com/interview-questions/docker-optimization-container-fundamentals-and-ci-cd-for-an-ml-model-service)
- [Docker for ML: MLOps engineer interviews (NerdLevelTech)](https://nerdleveltech.com/courses/mlops-engineer-interviews/learn/infrastructure-deployment/docker-for-ml)
- [Why is your Docker image 2GB? (KodeKloud scenario prep)](https://notes.kodekloud.com/docs/DevOps-Interview-Questions-and-Answers-Scenario-Based-Prep/Docker/Why-is-Your-Docker-Image-2GB/page)
- [CMD vs ENTRYPOINT (KodeKloud scenario prep)](https://notes.kodekloud.com/docs/DevOps-Interview-Questions-and-Answers-Scenario-Based-Prep/Docker/CMD-vs-ENTRYPOINT/page)
- [From 3.17 GB to 354 MB: Kubeflow image optimisation (DevOpsCube)](https://devopscube.com/kubeflow-docker-image-optmization/)
- [Docker interview questions for DevOps engineers (Medium)](https://muditmathur121.medium.com/day-21-docker-interview-questions-for-devops-engineer-18469b43603c)
- [7 common DevOps interview questions with real-world answers (DEV)](https://dev.to/yash_sonawane25/7-common-devops-interview-questions-with-real-world-answers-chc)
- [Why your Dockerized app won't die (Hynek Schlawack)](https://hynek.me/articles/docker-signals/)
- [Docker best practices: RUN, CMD and ENTRYPOINT (Docker blog)](https://www.docker.com/blog/docker-best-practices/)
