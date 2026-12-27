---
hook: "You need a Linux machine you are allowed to break. You can have one in about 15 minutes, for free."
highlight: "allowed to break"
level: Beginner
read: 5
knows:
  - how to open a terminal and paste a command
---

# Lecture 00: Get a Linux Machine to Practise On

## Learning Objectives

By the end of this page, you will be able to:

- Start a Linux machine on your own laptop
- Get into it, get out of it, and come back later
- Throw it away and start again

You don't need a second computer. You will run Linux inside the one you have. Nothing you do in there can harm your own files, unless you open them from it on purpose.

---

## 1. Pick your way in

| Your laptop | Do this | Why |
|---|---|---|
| **Windows** | [WSL](#2-windows-wsl) | Built into Windows, made by Microsoft |
| **Mac** | [Multipass](#3-mac-multipass) | A complete Ubuntu machine with one command |
| **Linux** | Nothing | Open a terminal and go to [step 5](#5-check-that-it-works) |
| **You already use Docker** | [A container](#4-shortcut-a-docker-container) | Fast, but a few lessons won't fully work |

> [!NOTE]
> A Mac terminal looks like Linux, and many commands are the same. But there is no `apt` and no `systemd`, and tools such as `sed` and `ps` behave a little differently. So use a real Linux for this module.

---

## 2. Windows: WSL

**WSL** (Windows Subsystem for Linux) runs Linux inside Windows.

1. Right-click the Start button and open **Terminal (Admin)** or **PowerShell (Admin)**.
2. Run this, then restart the computer when it asks:

```powershell
wsl --install
```

3. Ubuntu opens. Choose a user name and a password. You won't see the password while you type. That is normal.

Next time, open **Ubuntu** from the Start menu. To leave, type `exit`.

To start again from zero, which deletes everything inside: `wsl --unregister Ubuntu`, then `wsl --install -d Ubuntu`.

---

## 3. Mac: Multipass

**Multipass** is a free tool from the makers of Ubuntu. It creates a small Linux computer inside your Mac. This is called a **virtual machine**.

Install it from [multipass.run](https://canonical.com/multipass/install), or with Homebrew:

```bash
brew install --cask multipass
```

Create a machine and step into it:

```bash
multipass launch --name linux-lab
multipass shell linux-lab
```

You are now in Linux. To leave, type `exit`. The machine keeps running, so stop it when you are done for the day:

```bash
multipass stop linux-lab       # it starts again with: multipass shell linux-lab
```

To start again from zero, which deletes everything inside: `multipass delete --purge linux-lab`, then launch it again.

---

## 4. Shortcut: a Docker container

If Docker already runs on your laptop, this takes one minute:

```bash
docker run -it --name linux-lab --hostname gpu-node-01 ubuntu:24.04 bash
```

You are now inside, as the user `root`, who may do anything. Add the tools that this small image leaves out:

```bash
apt update && apt install -y sudo procps iproute2 nano curl less cron tmux
```

Type `exit` to leave, and come back with `docker start -ai linux-lab`.

**What won't work in a container:** `systemctl` and `journalctl` (lesson 4), because a container runs one program and not a whole system. Read those parts, or use Multipass or WSL for them.

---

## 5. Check that it works

Run these inside your Linux machine:

```bash
cat /etc/os-release      # which Linux is this?
whoami                   # who am I here?
df -h /                  # how much disk space is there?
```

The first one should say something like `Ubuntu 24.04`. A different version is fine.

Now make a file, look at it and delete it:

```bash
echo "hello linux" > note.txt
cat note.txt
rm note.txt
```

If you saw `hello linux`, you are ready.

---

## 6. When something goes wrong

| You see | Try |
|---|---|
| Windows: *Virtualization is not enabled* | Turn on virtualization in your computer's BIOS. Search for your laptop's name and "enable virtualization" |
| `multipass launch` hangs or times out | Check that a VPN isn't blocking it, then `multipass delete --purge linux-lab` and try again |
| `Permission denied` | Put `sudo` in front of the command. Lesson 3 explains why |
| `command not found` | The tool isn't installed yet: `sudo apt update && sudo apt install <name>` |

**Next:** [Lecture 01: Introduction to Linux](01-intro-to-linux.md).
