---
hook: "A whole Kubernetes cluster can run on your laptop. It costs nothing, and you can delete it with one command."
highlight: "on your laptop"
level: Beginner
read: 5
knows:
  - how to build and run a Docker container (Mission 1)
---

# Lecture 00: Set Up a Cluster on Your Laptop

## Learning Objectives

By the end of this page, you will be able to:

- Start a small Kubernetes cluster on your own laptop
- Run one app on it, open it in your browser and remove it
- Stop the cluster, or delete it and start again

A **cluster** is a group of computers that Kubernetes treats as one. At work it may be 50 servers. For learning, one pretend server on your laptop is enough, and almost every command is the same.

---

## 1. What you need

- **Docker**, running. If `docker ps` prints a table, you are fine.
- About **4 GB of free memory** and 20 GB of free disk space.
- Two small tools:

| Tool | What it does |
|---|---|
| **minikube** | creates the cluster and starts and stops it |
| **kubectl** | sends your commands to the cluster ("kube control") |

---

## 2. Install the two tools

**Mac**

```bash
brew install minikube kubectl
```

**Windows** (in PowerShell)

```powershell
winget install Kubernetes.minikube
winget install Kubernetes.kubectl
```

**Linux:** follow the short steps for [minikube](https://minikube.sigs.k8s.io/docs/start/) and [kubectl](https://kubernetes.io/docs/tasks/tools/install-kubectl-linux/).

Close the terminal, open a new one, and check:

```bash
minikube version
kubectl version --client
```

---

## 3. Start the cluster

```bash
minikube start --driver=docker --cpus=2 --memory=4g
```

The first start downloads about 1 GB, so give it a few minutes. Then ask the cluster which computers it has:

```bash
kubectl get nodes
```

```text
NAME       STATUS   ROLES           AGE   VERSION
minikube   Ready    control-plane   45s   v1.36.0
```

`Ready` is what you want. Your version number may differ.

Two add-ons are needed later in this module. Turn them on now:

```bash
minikube addons enable metrics-server    # measures CPU and memory, needed for autoscaling
minikube addons enable ingress           # lets web traffic in by address
```

---

## 4. Run something on it

This starts one web server, nginx, and gives it an address inside the cluster:

```bash
kubectl create deployment hello --image=nginx
kubectl expose deployment hello --port=80
kubectl get pods
```

Wait until the pod says `Running`. A **pod** is one running copy of your app. Now connect your laptop to it:

```bash
kubectl port-forward service/hello 8080:80
```

Leave that running and open [http://localhost:8080](http://localhost:8080). You should see "Welcome to nginx!". Press `Ctrl+C` to disconnect, then clean up:

```bash
kubectl delete service hello
kubectl delete deployment hello
```

---

## 5. Use your own image

The cluster can't see the images on your laptop until you copy them in:

```bash
minikube image load model-api:1.0
```

In your YAML file, also set `imagePullPolicy: IfNotPresent`. Otherwise Kubernetes may look for the image on the internet and fail with `ImagePullBackOff`.

---

## 6. Stop, start and delete

```bash
minikube stop       # at the end of the day. Your apps are still there tomorrow
minikube start      # carry on
minikube delete     # remove the whole cluster and start clean
```

---

## 7. When something goes wrong

| You see | Try |
|---|---|
| *Cannot connect to the Docker daemon* | Start Docker Desktop and wait until it says it is running |
| *Requested memory allocation is more than your system limit* | Give Docker more memory in its settings, or use `--memory=3g` |
| `kubectl` talks to another cluster | `kubectl config use-context minikube` |
| A pod stays in `Pending` | `kubectl describe pod <name>`, and read the last lines, called Events |
| It worked yesterday and is broken now | `minikube delete`, then start again. It is only a practice cluster |

> [!NOTE]
> This cluster has no GPU. That is fine for everything in this module and for [Project 2](../../../projects/project-02-kubernetes-serving/arena.md). GPUs come in Phase 2.

**Next:** [Lecture 01: Kubernetes Architecture](01-k8s-architecture.md).
