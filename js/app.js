const WORKSPACE_PATH = '/Users/joelvarghese/.gemini/antigravity/scratch/ML-Nexus-Resource-Hub';
let filesTree = [];
let flattenedFiles = [];
let currentFilePath = '';

// ── Study with ChatGPT ──
// ChatGPT reads the lesson from its raw GitHub URL, so the prompt stays short enough for a ?q= link.
const RAW_BASE = 'https://raw.githubusercontent.com/joevar5/ML-Nexus-Resource-Hub/main/';
const TUTOR_RULES = 'Be interactive: go one step at a time, ask me something, and wait for my reply before moving on. Use simple English and practical examples. I am learning this for real-world use and interviews.';
const CHATGPT_MODES = {
    teach: 'Teach me this lesson. First give a 3-line overview and the list of key concepts. Then explain them one at a time, and after each one ask me a short question to check I understood. If I get it wrong, explain it another way.',
    quiz: 'Quiz me on this lesson. Ask 8 questions one at a time, mixing multiple-choice, short-answer and "what happens if..." scenarios, getting harder as we go. After each answer, tell me if I was right and why. At the end give me a score and the topics I should review.',
    interview: 'Act as a senior interviewer for an AI/ML infrastructure role. Interview me on this lesson: one question at a time, with follow-up questions based on my answers like a real interviewer. After 5 questions, rate each answer and show what a strong answer would include.',
    practice: 'Give me one hands-on exercise based on this lesson that I can do on my laptop (code, commands or a small design). State the goal and what "done" looks like, but not the solution. Give hints only when I ask. When I paste my attempt, review it like a code reviewer.',
    revise: 'Help me revise this lesson fast. Give me a one-page cheat sheet, then 10 flashcards. Show the flashcards one at a time: the question first, and the answer only after I reply.',
    'sel-explain': 'Explain the selected text below in simple English: what it means, how it works internally, and a common misconception. Then ask me one question to check I understood.',
    'sel-example': 'Give me a concrete, real-world example of the selected text below (code or a production scenario), then ask me to predict what happens in a slightly changed version.',
    'sel-quiz': 'Quiz me on the selected text below: 3 questions, one at a time. Wait for my answer and tell me if I was right and why.',
};

function openChatGPT(mode, selection = '') {
    const title = flattenedFiles.find(f => f.path === currentFilePath)?.name || currentFilePath;
    const url = RAW_BASE + currentFilePath.split('/').map(encodeURIComponent).join('/');
    const topics = [...document.querySelectorAll('#markdown-content h2')]
        .slice(0, 15).map(h => h.textContent.trim()).join(' · ');

    let prompt = `${CHATGPT_MODES[mode]}\n\nLesson: "${title}"\nRead the full lesson here first: ${url}`;
    if (topics) prompt += `\nSections: ${topics}`;
    // shortcut: selection capped at 2000 chars to keep the link under browser URL limits
    if (selection) prompt += `\n\nSelected text:\n"""\n${selection.slice(0, 2000)}\n"""`;
    prompt += `\n\n${TUTOR_RULES}`;

    // ChatGPT can restore an old unsent draft over ?q=, so the prompt is also on the clipboard to paste
    navigator.clipboard?.writeText(prompt).catch(() => {});
    window.open(`https://chatgpt.com/?q=${encodeURIComponent(prompt)}`, '_blank', 'noopener');
}

// AI Skills popover on touch screens: open the chat app with the InfraDojo skill as the tutor prompt.
const SKILL_PROMPT = `Act as my InfraDojo tutor. Read the tutor skill here first and follow it: ${RAW_BASE}plugin/infradojo/skills/infradojo/SKILL.md\nThe lessons are in that repo. Start by asking what I want to learn: a lesson, a quiz, or a mock interview.\n\n${TUTOR_RULES}`;
document.querySelectorAll('.skp-dl[data-open]').forEach(a => { a.href = `${a.dataset.open}?q=${encodeURIComponent(SKILL_PROMPT)}`; });

let activeCategory = null;
let stats = { lessons: '0', designs: '0', projects: '0' };
// storage can be blocked (cookies off) or corrupted: either must not stop the site loading
let completedFiles; try { completedFiles = new Set(JSON.parse(localStorage.getItem('completed_files')) || []); } catch (e) { completedFiles = new Set(); }
// Agents Days 21-30 moved folders when the harness phase was added: carry saved progress over.
completedFiles = new Set([...completedFiles].map(p => p.replace(/Phase 4 - Production and Interview Practice\/(\d+)/, (_, d) =>
    d < 27 ? `Phase 4 - Production/${d}` : `Phase 6 - Interview Practice and Capstone/${+d + 4}`)));

function saveCompletedFiles() {
    try { localStorage.setItem('completed_files', JSON.stringify(Array.from(completedFiles))); } catch (e) { /* storage blocked: progress just won't persist */ }
}

function toggleFileCompletion(filePath) {
    if (completedFiles.has(filePath)) {
        completedFiles.delete(filePath);
    } else {
        completedFiles.add(filePath);
    }
    saveCompletedFiles();
    updateCategoryProgress();
    updateSidebarCompletionUI();
    updateReaderDoneBtn();
}

function updateCategoryProgress() {
    if (!activeCategory) return;
    const categoryDir = categories.find(c => c.name === activeCategory)?.dir;
    if (!categoryDir) return;

    const totalFiles = flattenedFiles.filter(f => f.path.startsWith(categoryDir) && f.type === 'file');
    const totalCount = totalFiles.length;
    const completedCount = totalFiles.filter(f => completedFiles.has(f.path)).length;

    const progressPercent = totalCount > 0 ? Math.round((completedCount / totalCount) * 100) : 0;

    document.getElementById('category-progress-text').innerText = `${progressPercent}% (${completedCount}/${totalCount})`;
    document.getElementById('category-progress-bar').style.width = `${progressPercent}%`;
}

function updateSidebarCompletionUI() {
    // "x/y" counts on modules, missions and projects
    document.querySelectorAll('.tree-folder .mod-count').forEach(c => {
        const el = c.closest('.tree-folder');
        const files = el._files || flattenedFiles.filter(f => f.path.startsWith(el.dataset.folderpath + '/')).map(f => f.path);
        c.textContent = `${files.filter(f => completedFiles.has(f)).length}/${files.length}`;
    });
    document.querySelectorAll('.tree-file').forEach(el => {
        const path = el.dataset.filepath;
        if (!path) return;

        const isCompleted = completedFiles.has(path);
        const markDoneBtn = el.querySelector('.mark-done-btn');
        const labelSpan = el.querySelector('.file-label');

        if (markDoneBtn) {
            markDoneBtn.innerText = isCompleted ? 'check_box' : 'check_box_outline_blank';
            if (isCompleted) {
                markDoneBtn.classList.remove('text-on-surface-variant/40');
                markDoneBtn.classList.add('text-primary');
            } else {
                markDoneBtn.classList.add('text-on-surface-variant/40');
                markDoneBtn.classList.remove('text-primary');
            }
        }

        if (labelSpan) {
            if (isCompleted) {
                labelSpan.classList.add('line-through', 'opacity-60');
            } else {
                labelSpan.classList.remove('line-through', 'opacity-60');
            }
        }
    });

    document.querySelectorAll('.tree-folder').forEach(el => {
        const folderpath = el.dataset.folderpath;
        if (!folderpath) return;

        const folderName = folderpath.split('/').pop();
        if (!folderName.startsWith('mod-')) return;

        const descendantFiles = flattenedFiles.filter(f => f.path.startsWith(folderpath + '/'));
        const labelSpan = el.querySelector('.folder-label');
        const bellIcon = el.querySelector('.revise-bell-icon');

        if (descendantFiles.length > 0) {
            const allCompleted = descendantFiles.every(f => completedFiles.has(f.path));

            if (labelSpan) {
                if (allCompleted) {
                    labelSpan.classList.add('line-through', 'opacity-60');
                } else {
                    labelSpan.classList.remove('line-through', 'opacity-60');
                }
            }

            if (bellIcon) {
                if (allCompleted) {
                    bellIcon.classList.remove('hidden');
                } else {
                    bellIcon.classList.add('hidden');
                }
            }
        }
    });
}

// ── Quick Revise: Leitner-system spaced repetition ──
// Each quizzed lesson sits in a box (1 = just failed/new, 5 = mastered). Passing a quiz
// moves it up a box (further out); failing resets it to box 1 (due again immediately).
const SRS_STORAGE_KEY = 'revise_srs_v1';
const SRS_BOX_INTERVAL_DAYS = [0, 1, 3, 7, 14]; // index 0 unused; box N -> index N

function loadSrsData() {
    try {
        return JSON.parse(localStorage.getItem(SRS_STORAGE_KEY) || '{}');
    } catch (e) {
        return {};
    }
}

function saveSrsData(data) {
    try {
        localStorage.setItem(SRS_STORAGE_KEY, JSON.stringify(data));
    } catch (e) {
        console.error('Failed to save revision schedule', e);
    }
}

// Called once a lesson's quiz is fully answered, to move it through the Leitner boxes.
function recordQuizResult(filePath, passed) {
    const srsData = loadSrsData();
    const prevBox = srsData[filePath]?.box || 0;
    const nextBox = passed ? Math.min(prevBox + 1, 5) : 1;
    const dueInDays = passed ? SRS_BOX_INTERVAL_DAYS[nextBox] : 0;

    srsData[filePath] = {
        box: nextBox,
        dueAt: Date.now() + dueInDays * 24 * 60 * 60 * 1000,
        reviewCount: (srsData[filePath]?.reviewCount || 0) + 1
    };

    saveSrsData(srsData);
}

// Returns { file, status } for a random Leitner-weighted lesson pick, or null if none exist.
function pickReviseCandidate() {
    // Scope to whichever lesson category the user is currently browsing — revising
    // ML & GenAI System Design shouldn't jump you into AI Infrastructure Engineer.
    const activeCat = categories.find(c => c.name === activeCategory && !c.customView && !c.locked);
    const categoryDir = activeCat ? activeCat.dir : null;

    let lessonFiles = flattenedFiles.filter(f => f.type === 'file' && isLessonFile(f.path));
    if (categoryDir) {
        lessonFiles = lessonFiles.filter(f => f.path.startsWith(categoryDir + '/'));
    }
    if (lessonFiles.length === 0) return null;

    const srsData = loadSrsData();
    const now = Date.now();

    const withStatus = lessonFiles
        .filter(f => f.path !== currentFilePath || lessonFiles.length === 1)
        .map(f => {
            const record = srsData[f.path];
            if (!record) return { file: f, box: 0, due: true, status: 'New lesson' };
            const due = record.dueAt <= now;
            const boxLabel = record.box >= 5 ? 'Mastered' : `Box ${record.box}`;
            return {
                file: f,
                box: record.box,
                due,
                status: due ? `${boxLabel} · due for revision` : `${boxLabel} · reviewed early`
            };
        });

    // Prefer lessons that are new or overdue; only fall back to "everything's fresh" if
    // literally nothing is due, so the button never goes dead.
    const duePool = withStatus.filter(c => c.due);
    const pool = duePool.length > 0 ? duePool : withStatus;

    // Weight toward weaker boxes (lower box = higher weight; new/never-quizzed = highest).
    const weighted = [];
    pool.forEach(c => {
        const weight = c.box === 0 ? 6 : Math.max(1, 6 - c.box);
        for (let i = 0; i < weight; i++) weighted.push(c);
    });

    return weighted[Math.floor(Math.random() * weighted.length)];
}

// Quick Revise only makes sense while actually reading a lesson/quiz — hide the FAB on
// Home, Coding, The Build Lab, and the Author page.
function setQuickReviseVisible(visible) {
    const btn = document.getElementById('quick-revise-btn');
    if (!btn) return;
    btn.classList.toggle('hidden', !visible);
    if (!visible) setStudyMenuOpen(false);
}

// Study with ChatGPT is for lessons only — not Build Labs (exercises) or Build Lab projects.
function isBuildPath(path) {
    return /\/(exercises|projects)\//.test(path) || path.startsWith('ML and GenAI Projects/');
}

function setStudyMenuOpen(open) {
    const menu = document.getElementById('study-menu');
    const toggle = document.getElementById('study-fab-toggle');
    if (!menu || !toggle) return;
    menu.hidden = !open;
    toggle.setAttribute('aria-expanded', String(open));
    if (open) menu.querySelector('[role="menuitem"]').focus();
}

// True for actual lesson + quiz content only — excludes exercises/labs/resources/projects/
// assessments (code sandboxes like deployment.yaml) and anything outside the two lesson-driven
// categories.
function isLessonFile(path) {
    if (!path.toLowerCase().endsWith('.md')) return false;

    if (path.startsWith('AI Infrastructure Engineer/')) {
        // Lecture notes are long-form reading, not a quick recap — only the quiz files
        // (short, structured Q&A built for active recall) qualify here.
        return path.includes('/lessons/') && path.includes('/quizzes/');
    }

    if (path.startsWith('ML and GenAI System Design/')) return true;

    // GenAI Atlas lessons are numbered markdown files with quizzes inline (no separate
    // quiz subfolder like AI Infra) — exclude README.md/track index pages, which aren't lessons.
    if (path.startsWith('GenAI Atlas/')) {
        const fileName = path.split('/').pop();
        return fileName.toLowerCase() !== 'readme.md';
    }

    return false;
}

// Set right before navigating to a Quick Revise pick; loadFile() consumes them once the
// picked lesson has finished rendering, to kick off the driver.js recap tour.
let pendingReviseTour = false;
let pendingReviseStatus = '';

// Jump to a Leitner-weighted lesson pick (new/overdue lessons favored) so the user can
// re-read it and retake its quiz.
function quickRevise() {
    const pick = pickReviseCandidate();

    if (!pick) {
        showToast('No lessons available to revise yet.', 'warning');
        return;
    }

    pendingReviseTour = true;
    pendingReviseStatus = pick.status;
    window.location.hash = toHash(pick.file.path);
}

// Guided driver.js recap tour: breadcrumb -> heading -> quiz (if the lesson has one).
function startReviseTour() {
    if (!window.driver || !window.driver.js) return;

    const matchedFile = flattenedFiles.find(f => f.path === currentFilePath);
    const lessonName = matchedFile ? matchedFile.name : currentFilePath.split('/').pop();
    const statusLine = pendingReviseStatus ? `<br><span class="revise-status-badge">${escapeHtml(pendingReviseStatus)}</span>` : '';
    pendingReviseStatus = '';

    // makeQuizInteractive() builds #quiz-scoreboard only when it detects quiz-shaped
    // content in the markdown — plain lesson docs (e.g. ML & GenAI System Design case
    // studies) never get one, so the recap step shouldn't reference a quiz that isn't there.
    const hasQuiz = !!document.getElementById('quiz-scoreboard');

    const steps = [
        {
            element: '#breadcrumbs',
            popover: {
                title: 'Quick Revise ⚡',
                description: `You're revisiting <strong>${escapeHtml(lessonName)}</strong>. Let's jog your memory.${statusLine}`,
                side: 'bottom',
                align: 'start'
            }
        },
        {
            element: '#markdown-content',
            popover: {
                title: 'Skim the key ideas',
                description: hasQuiz
                    ? 'Quickly scan back over the core concepts before the quiz.'
                    : 'Quickly scan back over the core concepts to refresh your memory.',
                side: 'top',
                align: 'start'
            }
        }
    ];

    if (hasQuiz) {
        steps.push({
            element: '#quiz-scoreboard',
            popover: {
                title: 'Test yourself',
                description: 'Retake the quiz below to check what stuck.',
                side: 'top',
                align: 'start'
            }
        });
    }

    const { driver } = window.driver.js;
    driver({
        showProgress: true,
        overlayOpacity: 0.6,
        stagePadding: 6,
        smoothScroll: true,
        steps
    }).drive();
}

function updateReaderDoneBtn() {
    const btn = document.getElementById('mark-done-page-btn');
    const icon = document.getElementById('mark-done-page-icon');
    const text = document.getElementById('mark-done-page-text');
    if (!btn || !icon || !text || !currentFilePath) return;

    const isCompleted = completedFiles.has(currentFilePath);
    if (isCompleted) {
        icon.innerText = 'check_box';
        text.innerText = 'Done';
        btn.className = "flex items-center gap-2 px-6 py-3 bg-primary text-on-primary font-bold rounded-lg transition-all font-label text-sm uppercase tracking-wide border border-primary";
    } else {
        icon.innerText = 'check_box_outline_blank';
        text.innerText = 'Mark as Done';
        btn.className = "flex items-center gap-2 px-6 py-3 bg-surface-container-high hover:bg-primary hover:text-on-primary text-on-surface font-bold rounded-lg transition-all font-label text-sm uppercase tracking-wide border border-outline-variant";
    }
}

// `customView`, when set, names a hand-built view (see showProjectsView etc.) that this
// category opens to instead of loading a markdown file — used for card/UI-driven sections
// that aren't backed by content files at all.
const categories = [
    { name: 'AI Infrastructure Engineer', dir: 'AI Infrastructure Engineer', icon: 'memory', group: 'Learn', blurb: 'The core path: Docker and Kubernetes to multi-GPU serving' },
    // Only the Agents track (34-Day Agentic AI Interview Prep Path) is published so far —
    // visibleFolders restricts the sidebar tree to that one subfolder until the rest unlocks.
    { name: 'GenAI Atlas', dir: 'GenAI Atlas', icon: 'auto_awesome', group: 'Learn', visibleFolders: ['Agents'], blurb: 'Agents, RAG and LLM engineering lessons' },
    { name: 'Deep Dives', dir: 'Deep Dives', icon: 'layers', group: 'Learn', customView: 'deep-dives', blurb: 'How vLLM, NCCL, torch.compile and the systems under them work inside' },
    { name: 'System Design', dir: 'System Design', icon: 'lan', group: 'Design', customView: 'system-design', blurb: 'Classic designs: rate limiters, feeds, chat, payments' },
    // cardView (not customView): the folder's lessons still open in the reader with their tree
    // and Quick Revise scope; only the category's landing page is the #ml-design card index.
    { name: 'ML & GenAI System Design', dir: 'ML and GenAI System Design', icon: 'schema', group: 'Design', cardView: 'ml-design', labels: { 'GENAI SD': 'GenAI System Design', MLSD: 'ML System Design' }, blurb: 'Design real ML and LLM systems, end to end' },
    { name: 'Engineering Blog Dissections', dir: 'Engineering Blog Dissections', icon: 'article', group: 'Read', customView: 'dissections', blurb: 'How real teams built ML infra in production' },
    { name: 'Research Papers', dir: 'Research Papers', icon: 'menu_book', group: 'Read', customView: 'papers', blurb: 'The papers ML infrastructure is built on' },
    { name: 'Coding', dir: 'Coding', icon: 'code', group: 'Practice', customView: 'coding', blurb: 'Platforms to practise ML and interview coding' },
    { name: 'The Build Lab', dir: 'ML and GenAI Projects', icon: 'terminal', group: 'Practice', customView: 'projects', blurb: 'Hands-on projects you build and ship' }
];
const MENU_GROUPS = ['Learn', 'Design', 'Read', 'Practice'];

// Card data for the hand-built Projects view (#projects). Edit this array to add/remove cards —
// no markdown files involved, so layout and behavior stay fully under UI control.
const mlProjects = [
    {
        title: 'MLForge',
        image: 'assets/projects/mlforge.svg',
        imageAlt: 'Pipeline from notebook to FastAPI, Kubernetes, training pipeline and monitoring',
        description: 'Engineered a full MLOps lifecycle from notebook to production: a FastAPI model-serving API deployed on Kubernetes, a tracked and versioned training pipeline, and live monitoring — the same path real ML platform teams ship on.',
        icon: 'rocket_launch',
        status: 'Live',
        tags: ['classical-ml'],
        link: 'AI Infrastructure Engineer/Phase 1 - Core AI Infrastructure & Foundations/phase-1-learning-plan.md',
        featured: true,
        journey: [
            { icon: 'api', label: 'Model API' },
            { icon: 'hub', label: 'Kubernetes' },
            { icon: 'timeline', label: 'Pipeline' },
            { icon: 'monitoring', label: 'Monitoring' },
            { icon: 'military_tech', label: 'Capstone' }
        ]
    },
    {
        title: 'Retrievo',
        image: 'ML and GenAI System Design/GENAI SD/miscellaneous/rag_overall_system_design.png',
        imageAlt: 'RAG system: document indexing, retrieval, then LLM generation',
        description: 'Architected an enterprise-grade RAG system for searching internal knowledge bases at scale — AI-driven document parsing and chunking, vector search, CLIP-powered multimodal retrieval, optional RAFT fine-tuning, and a custom 4-part eval suite to keep answers grounded and cited.',
        icon: 'find_in_page',
        status: 'Live',
        tags: ['genai'],
        link: 'ML and GenAI System Design/GENAI SD/Retrieval-Augmented Generation.md'
    },
    {
        title: 'GraphLink',
        image: 'ML and GenAI System Design/MLSD/1. Recommendation & Personalization/miscellaneous/pymk_fof_tree.png',
        imageAlt: 'A user, their friends, and friends of friends',
        description: 'Designed a graph-based friend-recommendation system for a billion-user social network — GNN-powered edge prediction over mutual-connection signals, feeding a two-stage candidate generation + ranking pipeline behind a LinkedIn-style "People You May Know."',
        icon: 'diversity_3',
        status: 'Live',
        tags: ['classical-ml'],
        link: 'ML and GenAI System Design/MLSD/1. Recommendation & Personalization/People You May Know.md'
    },
    {
        title: 'WatchNext',
        image: 'ML and GenAI System Design/MLSD/1. Recommendation & Personalization/miscellaneous/video_recommendation_multi_stage_prediction_pipeline.png',
        imageAlt: 'Two-stage pipeline: candidate generation then ranking',
        description: 'Built a two-stage recommendation pipeline — candidate retrieval + ranking — over a 10-billion-video catalog, engineered for a sub-200ms serving budget: the same core architecture behind YouTube\'s home-feed engine.',
        icon: 'smart_display',
        status: 'Live',
        tags: ['classical-ml'],
        link: 'ML and GenAI System Design/MLSD/1. Recommendation & Personalization/Video Recommendation System.md'
    },
    {
        title: 'AutoDraft',
        image: 'ML and GenAI System Design/GENAI SD/miscellaneous/gmail_smart_compose_suggested_words.png',
        imageAlt: 'Email draft with an inline suggested completion',
        description: 'Implemented a decoder-only Transformer for real-time inline text generation, Gmail Smart Compose-style — trained on ~1 billion emails and tuned for imperceptible ~100ms latency with high-confidence-only, bias-checked suggestions.',
        icon: 'edit_note',
        status: 'Live',
        tags: ['genai'],
        link: 'ML and GenAI System Design/GENAI SD/Gmail Smart Compose.md'
    },
    {
        title: 'SafeGuard',
        image: 'ML and GenAI System Design/MLSD/2. Trust & Safety/miscellaneous/harmful_content_detection_heterogeneous_post_data.png',
        imageAlt: 'A post split into its image, text and author signals',
        description: 'Designed a proactive moderation system for a 500M-posts-a-day social platform — multimodal fusion of text, image and author signals, with a multi-task classifier that scores violence, nudity, self-harm and hate speech at once.',
        icon: 'shield',
        status: 'Live',
        tags: ['classical-ml'],
        link: 'ML and GenAI System Design/MLSD/2. Trust & Safety/Harmful Content Detection.md'
    }
];

const sideProjects = [
    {
        title: 'JSON Trace',
        description: 'Lift off with the next-generation JSON visualizer. A highly interactive tool built to parse, format, and interactively trace JSON structures. Received high traffic and user engagement on Netlify.',
        icon: 'data_object',
        status: 'Live',
        tags: ['tools'],
        link: 'https://json-trace.joel-varghese.top/',
        external: true
    },
    {
        title: 'Timebox',
        description: 'A day planner that puts your tasks on an hourly timetable and tells you honestly whether they fit. Auto-schedules, learns how long tasks really take, and flags the ones you keep pushing back. No sign-up; tasks stay in your browser.',
        icon: 'timer',
        status: 'Live',
        tags: ['tools'],
        link: 'https://timebox.joel-varghese.top/',
        external: true
    }
];

const PROJECT_TAG_LABELS = { 'classical-ml': 'Classical ML', genai: 'Gen-AI', idea: 'Idea', tools: 'Tools' };

// Card data for the hand-built Coding view (#coding). Edit these arrays to add/remove tool
// cards — no markdown files involved, so layout and behavior stay fully under UI control.
// Each entry: { title, description, icon (Material Symbols name), tags (short chips), link (external URL) }
const mlCodingTools = [
    {
        title: 'LeetGPU',
        description: 'Write and optimize GPU/CUDA kernels in the browser — the go-to place to get hands-on with the low-level, hardware side of ML performance.',
        icon: 'developer_board',
        tags: ['CUDA','GPU kernels'],
        link: 'https://leetgpu.com/joevar'
    },
    {
        title: 'Grind75 ML',
        description: 'A wide-ranging, curated problem set spanning ML, LLM, and enterprise coding — the kind of ML problems real companies actually ask.',
        icon: 'checklist',
        tags: ['ML','LLM','Problem set'],
        link: 'https://123ofai.com/qnalab/lists/Grind75ML'
    },
    {
        title: 'AI Offerly — Career Guide',
        description: 'Real ML interview questions collected from different companies, organized to prep for actual interview loops.',
        icon: 'business_center',
        tags: ['Interviews','Real questions'],
        link: 'https://www.aiofferly.com/career-guide'
    },
    {
        title: 'AgenticPrep',
        description: 'Solve Python agent-loop, tool-calling, memory, RAG, and eval problems used in real AI engineering interviews.',
        icon: 'smart_toy',
        tags: ['Agents','RAG','Evals'],
        link: 'https://www.agenticprep.io/'
    },
    {
        title: 'Context Window',
        description: 'AI engineer interview prep: 400+ practice questions (100+ coding), worked answers, and video lessons.',
        icon: 'quiz',
        tags: ['400+ Qs','Video'],
        link: 'https://www.contextwindowprep.com/'
    }
];

const genericCodingTools = [
    {
        title: 'LeetCode',
        description: 'Classic data structures & algorithms practice — the baseline every coding interview still comes back to.',
        icon: 'code_blocks',
        tags: ['DSA','Algorithms'],
        link: 'https://leetcode.com/u/joevarghese/'
    },
    {
        title: 'AlgoMaster — Low-Level Design',
        description: 'Object-oriented and low-level system design interview practice, with worked-through case studies.',
        icon: 'account_tree',
        tags: ['LLD','OOP'],
        link: 'https://algomaster.io/interview/low-level-design'
    },
    {
        title: 'Hello Interview — AI Coding',
        description: 'Learn the latest AI-coding interview format that companies targeting AI roles are actually using.',
        icon: 'psychology',
        tags: ['AI coding','New format'],
        link: 'https://www.hellointerview.com/learn/ai-coding/overview/introduction'
    }
];

// A card with two actions: Read (the original, new tab) and Learn the core (side panel). Not one big link, so it is a div.
function coreCardHtml(t, i, featured) {
    const done = window.CorePanel?.isDone(t.core);
    return `
        <div class="ct-card ct-core-card projects-fade-item${featured ? ' ct-featured' : ''}${done ? ' is-done' : ''}" data-card-core="${escapeHtml(t.core)}" style="animation-delay: ${0.2 + i * 0.08}s;">
            <span class="ct-glow" aria-hidden="true"></span>
            <span class="ct-top">
                <span class="ct-icon material-symbols-outlined">${t.icon || 'code'}</span>
                <span class="ct-num">${String(i + 1).padStart(2, '0')}</span>
            </span>
            <h3>${escapeHtml(t.title)}</h3>
            <p>${escapeHtml(t.description || '')}</p>
            <span class="ct-tags">${(t.tags || []).map(x => `<span>${escapeHtml(x)}</span>`).join('')}</span>
            ${t.peek ? `<span class="ct-peek"><span class="material-symbols-outlined">school</span>You'll learn: ${escapeHtml(t.peek)}</span>` : ''}
            <span class="ct-foot">
                <a class="ct-read" href="${t.link}" target="_blank" rel="noopener noreferrer">Read<span class="material-symbols-outlined">arrow_outward</span></a>
                <button type="button" class="ct-cta ct-learn" data-core="${escapeHtml(t.core)}" aria-label="Learn the core: ${escapeHtml(t.title)}"><span class="ct-done material-symbols-outlined" aria-hidden="true">check_circle</span>Learn the core<span class="material-symbols-outlined">arrow_forward</span></button>
            </span>
        </div>`;
}

// Build a coding-tool card from its data object (see mlCodingTools / genericCodingTools).
function codingToolCardHtml(t, i, featured) {
    if (t.core) return coreCardHtml(t, i, featured);
    const inSite = t.link.startsWith('#');
    const host = inSite ? 'InfraDojo lesson' : new URL(t.link).hostname.replace(/^www\./, '');
    return `
        <a href="${t.link}"${inSite ? '' : ' target="_blank" rel="noopener noreferrer"'} class="ct-card projects-fade-item${featured ? ' ct-featured' : ''}" style="animation-delay: ${0.2 + i * 0.08}s;">
            <span class="ct-glow" aria-hidden="true"></span>
            <span class="ct-top">
                <span class="ct-icon material-symbols-outlined">${t.icon || 'code'}</span>
                <span class="ct-num">${String(i + 1).padStart(2, '0')}</span>
            </span>
            <h3>${escapeHtml(t.title)}</h3>
            <p>${escapeHtml(t.description || '')}</p>
            <span class="ct-tags">${(t.tags || []).map(x => `<span>${escapeHtml(x)}</span>`).join('')}</span>
            <span class="ct-foot">
                <span class="ct-host">${escapeHtml(host)}</span>
                <span class="ct-cta"><span class="ct-roll"><span>${t.cta || 'Visit'}</span><span aria-hidden="true">${t.cta || 'Visit'}</span></span><span class="material-symbols-outlined">${inSite ? 'arrow_forward' : 'arrow_outward'}</span></span>
            </span>
        </a>`;
}

// Render a grid of coding-tool cards, or a placeholder note if the array is empty.
function renderCodingToolGrid(gridEl, tools) {
    if (!tools.length) {
        gridEl.innerHTML = `
            <div class="col-span-full p-6 rounded-2xl border border-dashed border-outline-variant text-on-surface-variant text-sm">
                No tools added here yet.
            </div>`;
        return;
    }
    // bento: when the last row would be one short, the first card takes two columns
    // A Foundations framework card is always featured (wide + dark), like the ML framework card.
    const wide = tools.length % 3 === 2, framework = tools[0].tags?.[0] === 'Foundations';
    gridEl.innerHTML = tools.map((t, i) => codingToolCardHtml(t, i, i === 0 && (wide || framework))).join('');
}

const CODING_FLAP_WORDS = ['CUDA kernels', 'LLM coding', 'Agent loops', 'RAG + evals', 'DSA', 'Low-level design'];
const PROJECTS_FLAP_WORDS = ['Classical ML', 'RAG systems', 'Recommenders', 'Smart Compose', 'Safety models'];

// "Now reading" chip: the current word slides up into place every few seconds.
function startFlap(board, words) {
        let w = 0;
    const show = () => {
        const word = words[w++ % words.length];
        board.setAttribute('aria-label', word);
        board.innerHTML = `<span>${escapeHtml(word)}</span>`;
    };
    show();
    setInterval(() => { if (board.offsetParent) show(); }, 3200);
}

// One-time setup per view: flap ticker, cursor-tracked glow on cards (no tilt: user wants cards still), word-by-word reveal of intros.
function initCardFx(view, flapId, words) {
    if (view.dataset.fx) return;
    view.dataset.fx = '1';
    if (flapId) startFlap(document.getElementById(flapId), words);

    // Glow follows the cursor: at most one update per frame, transform-only so it stays on the compositor.
    let raf = 0, last = null, card = null, rect = null;
    view.addEventListener('pointermove', e => {
        last = e;
        if (raf) return;
        raf = requestAnimationFrame(() => {
            raf = 0;
            const c = last.target.closest('.ct-card');
            if (!c) return;
            if (c !== card) { card = c; rect = c.getBoundingClientRect(); }
            const x = (last.clientX - rect.left) / rect.width, y = (last.clientY - rect.top) / rect.height;
            const g = c.querySelector('.ct-glow');
            if (g) g.style.transform = `translate(${x * rect.width}px, ${y * rect.height}px)`;
        });
    });
    view.addEventListener('pointerout', e => {
        const c = e.target.closest('.ct-card');
        if (c && !c.contains(e.relatedTarget)) card = null;
    });
    window.addEventListener('scroll', () => { card = null; }, { passive: true }); // rect is stale after scroll

    const io = new IntersectionObserver(entries => entries.forEach(en => {
        if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); }
    }), { threshold: 0.4 });
    view.querySelectorAll('.ct-reveal').forEach(p => {
        p.innerHTML = p.textContent.trim().split(/\s+/).map((w, i) => `<span style="--i:${i}">${escapeHtml(w)}</span>`).join(' ');
        io.observe(p);
    });
}

// Populate the Coding view's card grids from mlCodingTools / genericCodingTools
function renderCodingView() {
    renderCodingToolGrid(document.getElementById('coding-ml-grid'), mlCodingTools);
    renderCodingToolGrid(document.getElementById('coding-generic-grid'), genericCodingTools);
    const pad = n => String(n).padStart(2, '0');
    document.getElementById('coding-count-ml').textContent = pad(mlCodingTools.length);
    document.getElementById('coding-count-gen').textContent = pad(genericCodingTools.length);
    document.getElementById('coding-count-total').textContent = mlCodingTools.length + genericCodingTools.length;
    initCardFx(document.getElementById('coding-view'), 'coding-flap', CODING_FLAP_WORDS);
}

// ── Engineering Blog Dissections (#dissections) ──
// Each post: { title, team, description (constraint → trade-off → what to steal), icon, tags, link }.
// Optional core + peek: a "Learn the core" panel (js/core-panel.js) from animations/<core>.core.json.
// Rendered with the Coding view's card (codingToolCardHtml), so the look stays shared.
const dissectionSections = [
    {
        title: 'Training at GPU-cluster scale',
        blurb: 'What breaks when a training job spans thousands of GPUs: networks, schedulers, health checks and failures.',
        posts: [
            {
                title: "Building Meta's GenAI infrastructure",
                team: 'Meta',
                description: 'Two 24,576-GPU H100 clusters built side by side, one on RoCE and one on InfiniBand, to learn which fabric holds up for Llama-scale training.',
                icon: 'hub', tags: ['Meta', 'GPU clusters', 'Networking'],
                link: 'https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/',
                core: 'dissections/meta-genai-infra',
                peek: 'Two fabrics, topology-aware scheduling, checkpoints'
            },
            {
                title: 'How Meta trains large language models at scale',
                team: 'Meta',
                description: 'Moving from many small jobs to a few huge ones: hardware failures, checkpointing, scheduling and network changes that one giant job forces.',
                icon: 'model_training', tags: ['Meta', 'Reliability', 'Training'],
                link: 'https://engineering.fb.com/2024/06/12/data-infrastructure/training-large-language-models-at-scale-meta/',
                core: 'dissections/meta-llm-training',
                peek: 'Failures at scale, spares, topology-aware collectives'
            },
            {
                title: 'Scaling Kubernetes to 7,500 nodes',
                team: 'OpenAI',
                description: 'Running research training on Kubernetes past its comfort zone: API server and etcd load, Prometheus limits, GPU health checks and team quotas.',
                icon: 'deployed_code', tags: ['OpenAI', 'Kubernetes', 'Scheduling'],
                link: 'https://openai.com/index/scaling-kubernetes-to-7500-nodes/',
                core: 'dissections/openai-kubernetes-7500',
                peek: 'API servers, GPU health checks, gang scheduling'
            }
        ]
    },
    {
        title: 'LLM inference and serving',
        blurb: 'KV cache, batching, kernels and quantization: how teams cut the cost of every generated token.',
        posts: [
            {
                title: 'Inside the Archive: the tech behind 2025 Wrapped',
                team: 'Spotify',
                description: 'About 1.4 billion LLM-written stories generated in a four-day batch: a distilled model, lock-free storage, LLM judges and a launch with nothing cold.',
                icon: 'auto_awesome', tags: ['Spotify', '2026', 'Batch LLM'],
                link: 'https://engineering.atspotify.com/2026/3/inside-the-archive-2025-wrapped',
                core: 'dissections/spotify-wrapped-2025',
                peek: 'Batch LLM generation, distillation, LLM-as-judge'
            },
            {
                title: 'Optimizing AI inference at Character.AI',
                team: 'Character.AI',
                description: 'Multi-query attention, hybrid local/global layers and cross-layer KV sharing shrink the KV cache, and a stateful cache reuses it across chat turns.',
                icon: 'memory', tags: ['Character.AI', 'KV cache', 'Cost'],
                link: 'https://blog.character.ai/optimizing-ai-inference-at-character-ai-2/',
                core: 'dissections/character-ai-inference',
                peek: 'KV cache shrinking, prefix caching, int8'
            },
            {
                title: 'vLLM: easy, fast and cheap LLM serving',
                team: 'vLLM',
                description: 'PagedAttention stores the KV cache in fixed-size blocks like OS virtual memory, so fragmentation stops wasting GPU memory and batches get much larger.',
                icon: 'view_module', tags: ['vLLM', 'PagedAttention', 'Serving'],
                link: 'https://blog.vllm.ai/2023/06/20/vllm.html',
                core: 'dissections/vllm-pagedattention',
                peek: 'PagedAttention, block tables, KV sharing'
            },
            {
                title: 'How continuous batching enables 23x throughput',
                team: 'Anyscale',
                description: 'Static batching waits on the longest request. Scheduling at the iteration level lets new requests join mid-batch, raising throughput and lowering latency.',
                icon: 'stacked_line_chart', tags: ['Anyscale', 'Batching', 'Throughput'],
                link: 'https://www.anyscale.com/blog/continuous-batching-llm-inference',
                core: 'dissections/anyscale-continuous-batching',
                peek: 'Static vs continuous batching, memory limits'
            },
            {
                title: 'LLM inference performance engineering',
                team: 'Databricks',
                description: 'Decode is memory-bandwidth bound. TTFT, time per output token and model bandwidth utilization tell you whether batching or more GPUs will help.',
                icon: 'speed', tags: ['Databricks', 'Latency', 'Metrics'],
                link: 'https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices',
                core: 'dissections/databricks-inference-engineering',
                peek: 'TTFT, TPOT, MBU and the batching trade-off'
            },
            {
                title: 'Accelerating generative AI with PyTorch II: GPT, fast',
                team: 'PyTorch',
                description: 'About 10x faster Llama decoding in native PyTorch: torch.compile, int8/int4 weight-only quantization, speculative decoding and tensor parallelism.',
                icon: 'bolt', tags: ['PyTorch', 'torch.compile', 'Quantization'],
                link: 'https://pytorch.org/blog/accelerating-generative-ai-2/',
                core: 'dissections/pytorch-gpt-fast',
                peek: 'torch.compile, int8/int4, speculative decoding'
            },
            {
                title: 'Fast and expressive LLM inference with SGLang',
                team: 'LMSYS',
                description: 'RadixAttention keeps KV cache in a radix tree so requests that share a prefix (system prompts, few-shot examples, agent loops) skip recomputing it.',
                icon: 'account_tree', tags: ['LMSYS', 'Prefix caching', 'Agents'],
                link: 'https://lmsys.org/blog/2024-01-17-sglang/',
                core: 'dissections/sglang-radixattention',
                peek: 'RadixAttention prefix reuse, LLM programs'
            },
            {
                title: 'A postmortem of three recent issues',
                team: 'Anthropic',
                description: 'Three overlapping infrastructure bugs (request routing, a TPU misconfiguration, a compiler bug in approximate top-k) quietly degraded output quality across hardware platforms.',
                icon: 'report', tags: ['Anthropic', 'Incident', 'Evals'],
                link: 'https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues',
                core: 'dissections/anthropic-postmortem-2025',
                peek: 'Routing, config and compiler bugs; prod evals'
            }
        ]
    },
    {
        title: 'ML platforms and feature stores',
        blurb: 'The internal platforms that take a model from notebook to production for hundreds of teams.',
        posts: [
            {
                title: 'Foundation model for personalized recommendation',
                team: 'Netflix',
                description: 'Replacing many separate recommenders with one GPT-style model trained on member histories, then sharing it through embeddings and fine-tuning.',
                icon: 'hub', tags: ['Netflix', '2025', 'RecSys'],
                link: 'https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39',
                core: 'dissections/netflix-foundation-model',
                peek: 'Interaction tokens, cold start, 3 ways to serve'
            },
            {
                title: "Uber's journey to Ray on Kubernetes",
                team: 'Uber',
                description: 'A global control plane that queues ML jobs and places them on team-owned GPU pools across Kubernetes clusters, so nobody picks a cluster by hand.',
                icon: 'deployed_code', tags: ['Uber', '2025', 'Ray + K8s'],
                link: 'https://www.uber.com/us/en/blog/ubers-journey-to-ray-on-kubernetes-ray-setup/',
                core: 'dissections/uber-ray-on-kubernetes',
                peek: 'Job federation, filter-then-score, idle GPUs'
            },
            {
                title: "Meet Michelangelo: Uber's machine learning platform",
                team: 'Uber',
                description: 'One end-to-end workflow for every team: manage data, train, evaluate, deploy, predict and monitor, with a shared feature store underneath.',
                icon: 'hub', tags: ['Uber', 'ML platform', 'Feature store'],
                link: 'https://www.uber.com/blog/michelangelo-machine-learning-platform/',
                core: 'dissections/uber-michelangelo',
                peek: '6-step ML workflow, feature store, serving'
            },
            {
                title: 'From predictive to generative AI',
                team: 'Uber',
                description: "How Michelangelo grew from classical models in 2016 to deep learning and then LLMs, and what had to change in the platform at each step.",
                icon: 'auto_awesome', tags: ['Uber', 'Platform evolution', 'LLMs'],
                link: 'https://www.uber.com/blog/from-predictive-to-generative-ai/',
                core: 'dissections/uber-predictive-to-generative',
                peek: 'Platform eras, 3 planes, GenAI gateway'
            },
            {
                title: 'How we built it: Stripe Radar',
                team: 'Stripe',
                description: 'A fraud model that scores every payment within the payment flow, and how its architecture changed to train faster and catch more fraud.',
                icon: 'shield', tags: ['Stripe', 'Fraud', 'Real-time ML'],
                link: 'https://stripe.com/blog/how-we-built-it-stripe-radar',
                core: 'dissections/stripe-radar',
                peek: '<100 ms fraud scoring, DNN-only, explanations'
            },
            {
                title: 'The winding road to better ML infrastructure',
                team: 'Spotify',
                description: 'Standardizing scattered ML workflows on TensorFlow Extended and Kubeflow Pipelines, and the platform trade-offs made along the way.',
                icon: 'route', tags: ['Spotify', 'TFX', 'Kubeflow'],
                link: 'https://engineering.atspotify.com/2019/12/the-winding-road-to-better-machine-learning-infrastructure-through-tensorflow-extended-and-kubeflow/',
                core: 'dissections/spotify-tfx-kubeflow',
                peek: 'Scala → TFX → Kubeflow, platform lessons'
            },
            {
                title: 'Using CockroachDB to reduce feature store costs by 75%',
                team: 'DoorDash',
                description: 'A feature store that serves real-time ranking at huge read volume, and the storage change that cut its cost by three quarters.',
                icon: 'database', tags: ['DoorDash', 'Feature store', 'Cost'],
                link: 'https://careersatdoordash.com/blog/using-cockroachdb-to-reduce-feature-store-costs-by-75/',
                core: 'dissections/doordash-cockroachdb-feature-store',
                peek: 'Redis vs CockroachDB, double-write migration'
            }
        ]
    }
];

// One ct-section per group; ids let initCardFx find the .ct-reveal intros.
function cardSectionHtml(i, title, blurb, count, inner) {
    return `<section class="ct-section">
        <header class="ct-head projects-fade-item" style="animation-delay: ${0.1 + i * 0.04}s;">
            <div>
                <span class="ct-eyebrow">${String(i + 1).padStart(2, '0')} / ${escapeHtml(title)}</span>
                <h2 class="ct-title">${escapeHtml(title)}</h2>
                <p class="ct-reveal">${escapeHtml(blurb)}</p>
            </div>
            <span class="ct-big" aria-hidden="true">${String(count).padStart(2, '0')}</span>
        </header>${inner}</section>`;
}

// Companies as 60-second stories (js/paper-stories.js with its DISSECTIONS settings): one bubble per team,
// six slides per write-up from its core.json. #dissections/<post-slug> opens that write-up's story.
// Logos in assets/logos; a team without one falls back to its first post's icon.
const TEAM_LOGOS = { Meta: 'meta.svg', OpenAI: 'openai.svg', Spotify: 'spotify.svg', 'Character.AI': 'character-ai.png', vLLM: 'vllm.svg', Anyscale: 'anyscale.svg', Databricks: 'databricks.svg',
    PyTorch: 'pytorch.svg', LMSYS: 'lmsys.png', Anthropic: 'anthropic.svg', Netflix: 'netflix.svg', Uber: 'uber.svg', Stripe: 'stripe.svg', DoorDash: 'doordash.svg' };
const dissectionStoryPaths = () => {
    const teams = new Map();
    dissectionSections.flatMap(d => d.posts).filter(p => p.core).forEach(p => {
        if (!teams.has(p.team)) teams.set(p.team, []);
        teams.get(p.team).push({ id: p.core.split('/').pop(), core: p.core, title: p.title, link: p.link, icon: p.icon });
    });
    return [...teams].map(([name, papers], i) => ({ name, papers, icon: papers[0].icon, color: PAPER_STORY_LOOK[i % PAPER_STORY_LOOK.length][1] }));
};
function openDissectionStoryLink(slug) {
    if (!slug || /^\d+$/.test(slug) || !window.PaperStories) return;
    dissectionStoryPaths().forEach((t, i) => {
        const k = t.papers.findIndex(x => x.id === slug);
        if (k >= 0) PaperStories.open(dissectionStoryPaths(), i, k, PaperStories.DISSECTIONS);
    });
}
function dissectionStoriesHtml() {
    return `<section class="psr projects-fade-item" aria-label="Write-ups as stories">
        <header class="psr-head"><h3><span class="material-symbols-outlined">auto_stories</span>Teams · 60 seconds a write-up</h3>
            <p>Tap a team: the problem, how they fixed it, a quick call and the numbers, one write-up at a time.</p></header>
        <div class="psr-row">${dissectionStoryPaths().map((p, i) => `<button type="button" class="psr-b" data-story="${i}" style="--i:${i};--p:0">
            <span class="psr-ring">${TEAM_LOGOS[p.name] ? `<span class="psr-face psr-logo"><img src="assets/logos/${TEAM_LOGOS[p.name]}" alt=""></span>` : `<span class="psr-face"><span class="material-symbols-outlined">${p.icon}</span></span>`}<span class="psr-n">${p.papers.length}</span></span>
            <span class="psr-name">${escapeHtml(p.name)}</span><small></small></button>`).join('')}</div></section>`;
}
function updateDissectionStories(view) {
    const seen = window.PaperStories?.seen(PaperStories.DISSECTIONS.seenKey) || new Set(), paths = dissectionStoryPaths();
    view.querySelectorAll('.psr-b').forEach((b, i) => { // ring fills green as the team's stories are finished
        const ps = paths[i].papers, n = ps.filter(p => seen.has(p.id)).length;
        b.style.setProperty('--p', Math.round(n / ps.length * 100));
        b.classList.toggle('is-done', n === ps.length);
        b.querySelector('small').textContent = n === ps.length ? 'Done' : n ? `${n} / ${ps.length} seen` : `~${ps.length} min`;
        b.setAttribute('aria-label', `${paths[i].name}: ${ps.length} write-ups, ${n} seen`);
    });
}

function renderDissectionsView() {
    const view = document.getElementById('dissections-view');
    if (view.dataset.rendered) return;
    view.dataset.rendered = '1';
    const posts = dissectionSections.flatMap(d => d.posts);
    document.getElementById('dissections-sections').innerHTML = dissectionStoriesHtml() + dissectionSections.map((d, i) =>
        cardSectionHtml(i, d.title, d.blurb, d.posts.length, `<div class="ct-grid"></div>`)).join('');
    view.querySelectorAll('.ct-grid').forEach((grid, i) =>
        renderCodingToolGrid(grid, dissectionSections[i].posts.map(p => ({ ...p, cta: 'Read' }))));
    document.getElementById('dissections-count-total').textContent = posts.length;
    document.getElementById('dissections-count-teams').textContent = new Set(posts.map(p => p.team)).size;
    document.getElementById('dissections-count-sections').textContent = dissectionSections.length;
    view.querySelector('.psr-row').addEventListener('click', e => { // open a team's story at its first unseen write-up
        const b = e.target.closest('[data-story]');
        if (!b || !window.PaperStories) return;
        const paths = dissectionStoryPaths(), t = paths[b.dataset.story], seen = PaperStories.seen(PaperStories.DISSECTIONS.seenKey);
        PaperStories.open(paths, +b.dataset.story, Math.max(0, t.papers.findIndex(p => !seen.has(p.id))), PaperStories.DISSECTIONS);
    });
    updateDissectionStories(view);
    document.addEventListener('story-seen', () => updateDissectionStories(view));
    document.addEventListener('click', e => { // [data-dd-jump] (story "Read the post") scrolls to that post's card and highlights it
        const core = e.target.closest('[data-dd-jump]')?.dataset.ddJump, card = core && view.querySelector(`.ct-card[data-card-core="${CSS.escape(core)}"]`);
        if (!card) return;
        card.scrollIntoView({ behavior: scrollMotion(), block: 'center' });
        card.classList.remove('is-flash'); void card.offsetWidth; card.classList.add('is-flash');
    });
    initCardFx(view);
}

// ── Research Papers (#papers) ──
// Each paper: [arXiv id, title, "Authors · Org", year, one-line takeaway, core?]. Links are built from the id.
// core (optional) = a "Learn the core" panel at animations/<core>.core.json.
const paperDomains = [
    {
        title: 'Distributed training',
        blurb: 'How one model gets split across thousands of GPUs: data, tensor, pipeline and sharded parallelism.',
        papers: [
            ['1706.03762', 'Attention Is All You Need', 'Vaswani et al. · Google', 2017, 'The transformer: the workload every system on this page exists to train and serve.', 'papers/transformer'],
            ['1710.03740', 'Mixed Precision Training', 'Micikevicius et al. · NVIDIA', 2017, 'FP16 math with FP32 master weights and loss scaling, the recipe that put Tensor Cores to work.', 'papers/mixed-precision'],
            ['1811.06965', 'GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism', 'Huang et al. · Google', 2018, 'Split layers across devices and feed micro-batches through to keep the pipeline busy.', 'papers/gpipe'],
            ['1909.08053', 'Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism', 'Shoeybi et al. · NVIDIA', 2019, 'Tensor parallelism: split each layer\'s matrix multiplies across GPUs inside a node.', 'papers/megatron-lm'],
            ['1910.02054', 'ZeRO: Memory Optimizations Toward Training Trillion Parameter Models', 'Rajbhandari et al. · Microsoft', 2019, 'Shard optimizer state, gradients and weights across data-parallel ranks instead of copying them.', 'papers/zero'],
            ['2104.04473', 'Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM', 'Narayanan et al. · NVIDIA', 2021, 'Combine tensor, pipeline and data parallelism to train on thousands of GPUs efficiently.', 'papers/megatron-ptdp'],
            ['2205.05198', 'Reducing Activation Recomputation in Large Transformer Models', 'Korthikanti et al. · NVIDIA', 2022, 'Sequence parallelism and selective recomputation cut activation memory without the full recompute cost.', 'papers/sequence-parallelism'],
            ['2304.11277', 'PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel', 'Zhao et al. · Meta', 2023, 'ZeRO-style sharding as a native PyTorch API, with lessons from running it in production.', 'papers/pytorch-fsdp']
        ]
    },
    {
        title: 'Attention and GPU kernels',
        blurb: 'Why memory movement, not FLOPs, sets the speed of attention, and the kernels that fixed it.',
        papers: [
            ['1805.02867', 'Online normalizer calculation for softmax', 'Milakov & Gimelshein · NVIDIA', 2018, 'Softmax in one pass over the data, the trick FlashAttention is built on.', 'papers/online-softmax'],
            ['2205.14135', 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness', 'Dao et al. · Stanford', 2022, 'Tile attention so it stays in on-chip SRAM: exact results, far less HBM traffic.', 'papers/flash-attention'],
            ['2307.08691', 'FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning', 'Dao · Academia', 2023, 'Better work split across thread blocks and warps, about twice as fast as v1.', 'papers/flash-attention-2'],
            ['2407.08608', 'FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision', 'Shah et al. · Academia & industry', 2024, 'Uses Hopper\'s asynchronous hardware and FP8 to push H100 utilization further.', 'papers/flash-attention-3']
        ]
    },
    {
        title: 'LLM serving',
        blurb: 'KV cache management, batching, disaggregation and speculative decoding.',
        papers: [
            ['2211.17192', 'Fast Inference from Transformers via Speculative Decoding', 'Leviathan et al. · Google', 2022, 'A small model drafts tokens and the large one checks them in parallel, with identical outputs.', 'papers/speculative-decoding'],
            ['2309.06180', 'Efficient Memory Management for Large Language Model Serving with PagedAttention', 'Kwon et al. · UC Berkeley', 2023, 'Page the KV cache like virtual memory: no fragmentation, bigger batches, shared prefixes.', 'papers/paged-attention'],
            ['2311.18677', 'Splitwise: Efficient generative LLM inference using phase splitting', 'Patel et al. · Microsoft', 2023, 'Run compute-bound prefill and memory-bound decode on separate machines suited to each.', 'papers/splitwise'],
            ['2312.07104', 'SGLang: Efficient Execution of Structured Language Model Programs', 'Zheng et al. · Academia', 2023, 'RadixAttention reuses KV cache across calls that share a prefix.', 'papers/sglang'],
            ['2401.09670', 'DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving', 'Zhong et al. · Academia', 2024, 'Optimize for goodput: requests served within both TTFT and per-token latency targets.', 'papers/distserve'],
            ['2403.02310', 'Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve', 'Agrawal et al. · Microsoft', 2024, 'Chunked prefill lets long prompts share batches with decodes without stalling them.', 'papers/sarathi-serve'],
            ['2401.10774', 'Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads', 'Cai et al. · Academia', 2024, 'Extra heads predict several future tokens: speculative decoding without a draft model.', 'papers/medusa']
        ]
    },
    {
        title: 'Quantization and low precision',
        blurb: 'Fewer bits per weight and activation, so models fit on fewer GPUs and decode faster.',
        papers: [
            ['2208.07339', 'LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale', 'Dettmers et al. · Academia & Meta', 2022, 'Outlier features break naive int8; keep them in FP16 and quantize the rest.', 'papers/llm-int8'],
            ['2209.05433', 'FP8 Formats for Deep Learning', 'Micikevicius et al. · NVIDIA, Arm, Intel', 2022, 'E4M3 and E5M2, the two FP8 formats Hopper GPUs run natively.', 'papers/fp8-formats'],
            ['2210.17323', 'GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers', 'Frantar et al. · Academia', 2022, 'One-shot 3 to 4-bit weight quantization using second-order error correction.', 'papers/gptq'],
            ['2211.10438', 'SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models', 'Xiao et al. · MIT & NVIDIA', 2022, 'Shift activation outliers into the weights so both can run in int8.', 'papers/smoothquant'],
            ['2306.00978', 'AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration', 'Lin et al. · MIT', 2023, 'Protect the few weights that matter most, chosen by activation size, for low-loss 4-bit.', 'papers/awq'],
            ['2305.14314', 'QLoRA: Efficient Finetuning of Quantized LLMs', 'Dettmers et al. · Academia', 2023, 'Fine-tune a 65B model on one 48 GB GPU: a 4-bit frozen base plus LoRA adapters.', 'papers/qlora']
        ]
    },
    {
        title: 'Scaling and mixture of experts',
        blurb: 'How much compute, data and hardware a model needs, and how sparse experts change the math.',
        papers: [
            ['2001.08361', 'Scaling Laws for Neural Language Models', 'Kaplan et al. · OpenAI', 2020, 'Loss falls as a power law in parameters, data and compute.', 'papers/scaling-laws'],
            ['2203.15556', 'Training Compute-Optimal Large Language Models', 'Hoffmann et al. · DeepMind', 2022, 'Chinchilla: grow training tokens with parameters; most earlier models were undertrained.', 'papers/chinchilla'],
            ['2006.16668', 'GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding', 'Lepikhin et al. · Google', 2020, 'Mixture-of-experts plus automatic sharding to train a 600B-parameter model.', 'papers/gshard'],
            ['2101.03961', 'Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity', 'Fedus et al. · Google', 2021, 'Route each token to one expert: simpler, cheaper and more stable MoE.', 'papers/switch-transformer'],
            ['2407.21783', 'The Llama 3 Herd of Models', 'Grattafiori et al. · Meta', 2024, 'Read the infrastructure sections: 16K H100s, 4D parallelism and how often the job was interrupted.', 'papers/llama-3'],
            ['2412.19437', 'DeepSeek-V3 Technical Report', 'DeepSeek-AI · DeepSeek', 2024, 'FP8 training, DualPipe and a 671B MoE trained for about 2.8M H800 GPU hours.', 'papers/deepseek-v3']
        ]
    },
    {
        title: 'ML systems and frameworks',
        blurb: 'The frameworks and runtimes the rest of the stack sits on.',
        papers: [
            ['1605.08695', 'TensorFlow: A system for large-scale machine learning', 'Abadi et al. · Google', 2016, 'Dataflow graphs mapped onto heterogeneous devices and clusters.', 'papers/tensorflow'],
            ['1612.03079', 'Clipper: A Low-Latency Online Prediction Serving System', 'Crankshaw et al. · UC Berkeley', 2016, 'An early model-serving layer: adaptive batching, caching and model selection behind one API.', 'papers/clipper'],
            ['1712.05889', 'Ray: A Distributed Framework for Emerging AI Applications', 'Moritz et al. · UC Berkeley', 2017, 'Tasks and actors on one runtime, the base for Ray Train and Ray Serve.', 'papers/ray'],
            ['1912.01703', 'PyTorch: An Imperative Style, High-Performance Deep Learning Library', 'Paszke et al. · Meta', 2019, 'Eager execution that stays fast: the design choices behind PyTorch.', 'papers/pytorch']
        ]
    }
];
const PAPERS_READ_KEY = 'papers_read';
// Reading paths: arXiv ids in reading order. They also fill "Read before / Read next" in each paper's panel.
const PAPER_PATHS = [
    ['Attention kernels', ['1805.02867', '2205.14135', '2307.08691', '2407.08608']],
    ['Fitting a model in memory', ['1710.03740', '1910.02054', '2304.11277']],
    ['Splitting a model across GPUs', ['1811.06965', '1909.08053', '2104.04473', '2205.05198']],
    ['The KV cache', ['2309.06180', '2312.07104']],
    ['Prefill vs decode', ['2311.18677', '2401.09670', '2403.02310']],
    ['Faster decoding', ['2211.17192', '2401.10774']],
    ['4-bit weights', ['2210.17323', '2306.00978', '2305.14314']],
    ['8-bit activations', ['2208.07339', '2211.10438', '2209.05433']],
    ['Scale and sparsity', ['2001.08361', '2203.15556', '2006.16668', '2101.03961', '2412.19437']]
];
// Chip names for papers whose title has no short "Name:" prefix
const PAPER_SHORT = { '1805.02867': 'Online softmax', '1710.03740': 'Mixed precision', '2104.04473': 'Megatron-LM at scale', '2205.05198': 'Sequence parallelism', '2309.06180': 'PagedAttention', '2403.02310': 'Sarathi-Serve', '2211.17192': 'Speculative decoding', '2209.05433': 'FP8 formats', '2001.08361': 'Scaling laws', '2203.15556': 'Chinchilla', '2412.19437': 'DeepSeek-V3', '2407.21783': 'Llama 3' };
const paperById = id => paperDomains.flatMap(d => d.papers).find(p => p[0] === id);
const paperRef = id => { const p = paperById(id); return p && { title: PAPER_SHORT[id] || p[1].split(':')[0], core: p[5], href: `https://arxiv.org/abs/${id}`, id }; };
function paperLineage(coreId) {
    const me = paperDomains.flatMap(d => d.papers).find(p => p[5] === coreId);
    if (!me) { // a section card (e.g. a deep dive) lists the papers to read first in `papers`
        const item = Object.values(SECTION_VIEWS).flatMap(v => v.sections.flatMap(s => s.items || [])).find(i => i.core === coreId);
        return item?.papers ? { before: item.papers.map(paperRef).filter(Boolean), after: [] } : null;
    }
    const before = [], after = [];
    for (const [, ids] of PAPER_PATHS) {
        const i = ids.indexOf(me[0]);
        if (i > 0) before.push(paperRef(ids[i - 1]));
        if (i >= 0 && i < ids.length - 1) after.push(paperRef(ids[i + 1]));
    }
    return { before: before.filter(Boolean), after: after.filter(Boolean) };
}

// Reading paths as 60-second stories (js/paper-stories.js): one bubble per path, six slides per paper.
// "Foundations" is a story only (not in PAPER_PATHS) so it adds no "Read before / next" links to the panels.
const PAPER_STORY_EXTRA = ['Foundations', ['1706.03762', '1605.08695', '1612.03079', '1712.05889', '1912.01703', '2407.21783']];
// One drawing (40×40) and one accent colour per path. Classes: a = amber, m = faded, o = outline, l = line, al = amber line, d = dashed (css/paper-stories.css)
const PAPER_STORY_LOOK = [
    // causal attention map: each token looks back, diagonal lit
    ['<rect x="3" y="3" width="7" height="7" rx="1.5" class="a"/><rect x="12" y="3" width="7" height="7" rx="1.5" class="m"/><rect x="21" y="3" width="7" height="7" rx="1.5" class="m"/><rect x="30" y="3" width="7" height="7" rx="1.5" class="m"/><rect x="3" y="12" width="7" height="7" rx="1.5"/><rect x="12" y="12" width="7" height="7" rx="1.5" class="a"/><rect x="21" y="12" width="7" height="7" rx="1.5" class="m"/><rect x="30" y="12" width="7" height="7" rx="1.5" class="m"/><rect x="3" y="21" width="7" height="7" rx="1.5"/><rect x="12" y="21" width="7" height="7" rx="1.5"/><rect x="21" y="21" width="7" height="7" rx="1.5" class="a"/><rect x="30" y="21" width="7" height="7" rx="1.5" class="m"/><rect x="3" y="30" width="7" height="7" rx="1.5"/><rect x="12" y="30" width="7" height="7" rx="1.5"/><rect x="21" y="30" width="7" height="7" rx="1.5"/><rect x="30" y="30" width="7" height="7" rx="1.5" class="a"/>', '#2563eb'],
    // blocks packed into a fixed box, the last one dropping in
    ['<path class="l" d="M5 9v26h30V9"/><rect x="9" y="22" width="10" height="9" rx="1.5"/><rect x="21" y="27" width="10" height="4" rx="1.5"/><rect x="9" y="15" width="10" height="5" rx="1.5" class="m"/><rect x="21" y="8" width="10" height="9" rx="1.5" class="a"/><path class="l al" d="M26 19.5v4.5"/>', '#db2777'],
    // one model bar cut across three GPUs
    ['<rect x="3" y="5" width="10" height="9" rx="1.5"/><rect x="15" y="5" width="10" height="9" rx="1.5" class="a"/><rect x="27" y="5" width="10" height="9" rx="1.5"/><path class="l" d="M8 17v6M20 17v6M32 17v6"/><rect x="4" y="26" width="8" height="8" rx="1.5" class="o"/><rect x="16" y="26" width="8" height="8" rx="1.5" class="o"/><rect x="28" y="26" width="8" height="8" rx="1.5" class="o"/>', '#7c3aed'],
    // K and V rows: cached cells, the new one lit, a free slot
    ['<rect x="3" y="8" width="7" height="10" rx="1.5"/><rect x="12" y="8" width="7" height="10" rx="1.5"/><rect x="21" y="8" width="7" height="10" rx="1.5" class="a"/><rect x="30" y="8" width="7" height="10" rx="1.5" class="o"/><rect x="3" y="22" width="7" height="10" rx="1.5"/><rect x="12" y="22" width="7" height="10" rx="1.5"/><rect x="21" y="22" width="7" height="10" rx="1.5" class="a"/><rect x="30" y="22" width="7" height="10" rx="1.5" class="o"/>', '#0891b2'],
    // prefill takes the prompt at once, decode goes token by token
    ['<rect x="3" y="7" width="14" height="26" rx="1.5"/><path class="l" d="M20.5 20h3"/><rect x="27" y="7" width="7" height="6" rx="1.5" class="a"/><rect x="27" y="17" width="7" height="6" rx="1.5" class="a"/><rect x="27" y="27" width="7" height="6" rx="1.5" class="o"/>', '#ea580c'],
    // speculative decoding: jump over several accepted tokens
    ['<path class="l al" d="M6.5 19C10 5 27 5 32 16"/><path class="l al" d="M27 14.5l5.3 2.3 2-5.4"/><rect x="3" y="23" width="7" height="9" rx="1.5"/><rect x="12" y="23" width="7" height="9" rx="1.5"/><rect x="21" y="23" width="7" height="9" rx="1.5"/><rect x="30" y="23" width="7" height="9" rx="1.5" class="a"/>', '#4f46e5'],
    // 16 bits squeezed to 4 (drawn 8 to 2)
    ['<rect x="3.0" y="5" width="3" height="11" rx="1"/><rect x="7.4" y="5" width="3" height="11" rx="1"/><rect x="11.8" y="5" width="3" height="11" rx="1"/><rect x="16.200000000000003" y="5" width="3" height="11" rx="1"/><rect x="20.6" y="5" width="3" height="11" rx="1"/><rect x="25.0" y="5" width="3" height="11" rx="1"/><rect x="29.400000000000002" y="5" width="3" height="11" rx="1"/><rect x="33.800000000000004" y="5" width="3" height="11" rx="1"/><path class="l" d="M5 19.5l9.5 5M35 19.5l-9.5 5"/><rect x="15" y="26" width="4" height="10" rx="1" class="a"/><rect x="21" y="26" width="4" height="10" rx="1" class="a"/>', '#be123c'],
    // activations with one outlier past the 8-bit range
    ['<rect x="3" y="28" width="5" height="7" rx="1.5"/><rect x="10" y="24" width="5" height="11" rx="1.5"/><rect x="17" y="20" width="5" height="15" rx="1.5"/><rect x="24" y="4" width="5" height="31" rx="1.5" class="a"/><rect x="31" y="26" width="5" height="9" rx="1.5"/><path class="l d" d="M3 15h18M32 15h5"/>', '#a16207'],
    // mixture of experts: the router lights one expert
    ['<path class="l" d="M10 20L28 6M10 20l18 4.7M10 20l18 14"/><path class="l al" d="M10 20l18-4.7"/><circle cx="8" cy="20" r="4.5"/><circle cx="31" cy="6" r="3.8" class="m"/><circle cx="31" cy="15.3" r="3.8" class="a"/><circle cx="31" cy="24.7" r="3.8" class="m"/><circle cx="31" cy="34" r="3.8" class="m"/>', '#9333ea'],
    // stacked layers
    ['<path d="M20 20l16 7-16 7-16-7z" class="m"/><path d="M20 13l16 7-16 7-16-7z"/><path d="M20 6l16 7-16 7-16-7z" class="a"/>', '#475569']
];
const paperStoryPaths = () => [...PAPER_PATHS, PAPER_STORY_EXTRA].map(([name, ids], i) => ({
    name, art: PAPER_STORY_LOOK[i % PAPER_STORY_LOOK.length][0], color: PAPER_STORY_LOOK[i % PAPER_STORY_LOOK.length][1],
    papers: ids.map(paperRef).filter(p => p?.core)
}));
// Shared links: #papers/<path-slug> opens that path's story, #papers/<paper-slug> (e.g. flash-attention) opens that paper in its path
function openPaperStoryLink(slug) {
    if (!slug || /^\d+$/.test(slug) || !window.PaperStories) return;
    const paths = paperStoryPaths(), pi = paths.findIndex(p => PaperStories.slug(p.name) === slug);
    if (pi >= 0) return PaperStories.open(paths, pi, 0);
    for (const [i, p] of paths.entries()) {
        const k = p.papers.findIndex(x => x.core.split('/').pop() === slug);
        if (k >= 0) return PaperStories.open(paths, i, k);
    }
}
function paperStoriesHtml() {
    return `<section class="psr projects-fade-item" aria-label="Reading paths as stories">
        <header class="psr-head"><h3><span class="material-symbols-outlined">auto_stories</span>Reading paths · 60 seconds a paper</h3>
            <p>Tap a path: the problem, the trick, a quick guess and the numbers, one paper at a time.</p></header>
        <div class="psr-row">${paperStoryPaths().map((p, i) => `<button type="button" class="psr-b" data-story="${i}" style="--i:${i};--p:0">
            <span class="psr-ring"><span class="psr-face"><svg class="psr-art" viewBox="0 0 40 40" aria-hidden="true">${p.art}</svg></span><span class="psr-n">${p.papers.length}</span></span>
            <span class="psr-name">${escapeHtml(p.name)}</span><small></small></button>`).join('')}</div></section>`;
}

function renderPapersView() {
    if (window.CorePanel) CorePanel.lineage = paperLineage;
    const view = document.getElementById('papers-view');
    const total = paperDomains.reduce((n, d) => n + d.papers.length, 0);
    let read;
    try { read = new Set(JSON.parse(localStorage.getItem(PAPERS_READ_KEY)) || []); } catch (e) { read = new Set(); }
    const update = () => {
        document.getElementById('papers-count-read').textContent = read.size;
        view.querySelector('.pp-bar span').style.width = `${(read.size / total) * 100}%`;
        view.querySelector('.pp-progress small').textContent = `${read.size} / ${total} read · saved in this browser`;
        const seen = window.PaperStories?.seen() || new Set(), paths = paperStoryPaths();
        view.querySelectorAll('.psr-b').forEach((b, i) => { // ring fills green as the path's stories are finished
            const ps = paths[i].papers, n = ps.filter(p => seen.has(p.id)).length;
            b.style.setProperty('--p', Math.round(n / ps.length * 100));
            b.classList.toggle('is-done', n === ps.length);
            b.querySelector('small').textContent = n === ps.length ? 'Done' : n ? `${n} / ${ps.length} seen` : `~${ps.length} min`;
            b.setAttribute('aria-label', `${paths[i].name}: ${ps.length} papers, ${n} seen`);
        });
    };
    if (view.dataset.rendered) return update();
    view.dataset.rendered = '1';

    let n = 0;
    const row = ([id, title, by, year, note, core]) => `
        <li class="pp-row${read.has(id) ? ' is-read' : ''}${core && window.CorePanel?.isDone(core) ? ' is-done' : ''}" id="pp-${id}"${core ? ` data-card-core="${core}"` : ''}>
            <span class="pp-num">${String(++n).padStart(2, '0')}</span>
            <label class="pp-check"><input type="checkbox" data-id="${id}"${read.has(id) ? ' checked' : ''} aria-label="Mark “${escapeHtml(title)}” as read"></label>
            <div class="pp-body">
                <a class="pp-title" href="https://arxiv.org/abs/${id}" target="_blank" rel="noopener noreferrer">${escapeHtml(title)}</a>
                <span class="pp-meta">${escapeHtml(by)} · ${year}</span>
                <p>${escapeHtml(note)}</p>
            </div>
            <span class="pp-links">
                <a href="https://arxiv.org/abs/${id}" target="_blank" rel="noopener noreferrer">Read</a>
                <a href="https://arxiv.org/pdf/${id}" target="_blank" rel="noopener noreferrer">PDF</a>
                ${core ? `<button type="button" class="ct-cta ct-learn" data-core="${core}" aria-label="Learn the core of “${escapeHtml(title)}”">Learn the core</button>` : ''}
            </span>
        </li>`;
    const top = paperStoriesHtml();
    document.getElementById('papers-sections').innerHTML =
        top + `<div class="pp-progress projects-fade-item"><div class="pp-bar"><span></span></div><small></small></div>`
        + paperDomains.map((d, i) => cardSectionHtml(i, d.title, d.blurb, d.papers.length, `<ol class="pp-list">${d.papers.map(row).join('')}</ol>`)).join('');
    view.addEventListener('change', e => {
        const id = e.target.dataset?.id;
        if (!id) return;
        e.target.checked ? read.add(id) : read.delete(id);
        e.target.closest('.pp-row').classList.toggle('is-read', e.target.checked);
        try { localStorage.setItem(PAPERS_READ_KEY, JSON.stringify([...read])); } catch (err) { /* storage blocked: progress just won't persist */ }
        update();
    });
    view.querySelector('.psr-row').addEventListener('click', e => { // open a path's story at its first unseen paper
        const b = e.target.closest('[data-story]');
        if (!b || !window.PaperStories) return;
        const paths = paperStoryPaths(), path = paths[b.dataset.story], seen = PaperStories.seen();
        PaperStories.open(paths, +b.dataset.story, Math.max(0, path.papers.findIndex(p => !seen.has(p.id))));
    });
    document.addEventListener('story-seen', update);
    document.addEventListener('click', e => { // [data-pp-jump] (story "Read the paper") scrolls to that paper's row and highlights it
        const id = e.target.closest('[data-pp-jump]')?.dataset.ppJump, li = id && document.getElementById('pp-' + id);
        if (!li) return;
        li.scrollIntoView({ behavior: scrollMotion(), block: 'center' });
        li.classList.remove('is-flash'); void li.offsetWidth; li.classList.add('is-flash');
    });
    document.addEventListener('core-done', update);
    document.getElementById('papers-count-total').textContent = total;
    document.getElementById('papers-count-domains').textContent = paperDomains.length;
    update();
    initCardFx(view);
}

// ── Section card views: #ml-design (#system-design is the day calendar in js/sd-days.js, #deep-dives is js/deep-dives.js) ──
// Each section: { title, blurb, items } or { title, blurb, dir } (dir: lessons indexed from structure.json).
// Items use the dissection card shape; core + peek add a "Learn the core" panel (animations/<core>.core.json).
const SECTION_VIEWS = {
    'ml-design': {
        cat: 'ML & GenAI System Design',
        sections: [
            { title: 'ML system design lessons', blurb: 'The course lessons: a framework, then full designs from problem framing to monitoring.', dir: 'ML and GenAI System Design/MLSD' },
            { title: 'GenAI system design lessons', blurb: 'Designing systems around LLMs: data, model, retrieval and evaluation.', dir: 'ML and GenAI System Design/GENAI SD' },
            {
                title: 'Real-world cases',
                blurb: 'The same designs as production teams shipped them, with the numbers they reported.',
                items: [
                    { title: 'Home feed multi-objective optimization', team: 'Pinterest', description: 'The blending stage after ranking: why diversity matters long-term, and moving from DPP to SSD.', icon: 'view_quilt', tags: ['Pinterest', '2026', 'Feed ranking'], link: 'https://medium.com/pinterest-engineering/evolution-of-multi-objective-optimization-at-pinterest-home-feed-06657e33cd10', core: 'ml-design/pinterest-home-feed-moo', peek: 'Blending, DPP → SSD, soft-spacing' },
                    { title: 'A reactive fraud prevention platform', team: 'Monzo', description: 'Detectors, action controls and a selector, written as pure functions and rate-limited when they act.', icon: 'gpp_maybe', tags: ['Monzo', '2025', 'Fraud'], link: 'https://monzo.com/blog/build-a-reactive-fraud-prevention-platform', core: 'ml-design/monzo-fraud-platform', peek: 'Control network, feature freshness, safe actions' },
                    { title: 'Adaptive Ranking Model for ads', team: 'Meta', description: 'Serving LLM-scale ads ranking in a sub-second budget: per-request compute, FP8 and sharded embeddings.', icon: 'ads_click', tags: ['Meta', '2026', 'Ads CTR'], link: 'https://engineering.fb.com/2026/03/31/ml-applications/meta-adaptive-ranking-model-bending-the-inference-scaling-curve-to-serve-llm-scale-models-for-ads/', core: 'ml-design/meta-adaptive-ranking', peek: 'Request-level compute, selective FP8' },
                    { title: 'Multi-locale RAG for customer support', team: 'Ring / AWS', description: 'One central knowledge base with locale filters instead of a RAG deployment per region.', icon: 'travel_explore', tags: ['AWS', '2026', 'RAG'], link: 'https://aws.amazon.com/blogs/machine-learning/how-ring-scales-global-customer-support-with-amazon-bedrock-knowledge-bases', core: 'ml-design/ring-multilocale-rag', peek: 'Locale metadata, evaluate then promote' },
                    { title: 'Rebuilding AI infrastructure around an LLM gateway', team: 'WRITER', description: 'One OpenAI-compatible API, live config, reusable guardrails and per-request cost for every provider.', icon: 'router', tags: ['WRITER', '2025', 'LLM gateway'], link: 'https://writer.com/engineering/rebuilding-ai-infrastructure-scale-llm-gateway', core: 'ml-design/writer-llm-gateway', peek: 'One API, config not deploys, guardrails' }
                ]
            }
        ]
    }
};

// Cards of a section: hand-written items, or every published lesson under `dir` (README files skipped)
function sectionItems(sec) {
    if (sec.items) return sec.items;
    const files = [];
    const walk = (nodes, folder) => nodes.forEach(n => n.type === 'directory' ? walk(n.children || [], n.name.replace(/^\d+\.\s*/, ''))
        : (!/readme\.md$/i.test(n.path) && files.push({ ...n, folder })));
    const parts = sec.dir.split('/');
    let node = { children: filesTree };
    for (const p of parts) node = node?.children?.find(n => n.name === p);
    walk(node?.children || [], '');
    return files.map(f => ({
        title: f.name.replace(/\s+System Design$/, ''),
        description: f.folder === 'Foundations' ? 'The step-by-step framework every design lesson here follows.'
            : `${f.folder || 'GenAI'}: a full design, from framing the problem to running it in production.`,
        icon: 'schema', tags: [f.folder || 'GenAI', 'Lesson'].filter(Boolean),
        link: '#' + toHash(f.path), cta: 'Open lesson'
    }));
}

function renderSectionView(key) {
    if (window.CorePanel) CorePanel.lineage = paperLineage;
    const view = document.getElementById(key + '-view');
    if (view.dataset.rendered) return;
    view.dataset.rendered = '1';
    const secs = SECTION_VIEWS[key].sections, lists = secs.map(sectionItems), all = lists.flat();
    view.querySelector('.sv-sections').innerHTML = secs.map((d, i) =>
        cardSectionHtml(i, d.title, d.blurb, lists[i].length, `<div class="ct-grid"></div>`)).join('');
    view.querySelectorAll('.ct-grid').forEach((grid, i) => renderCodingToolGrid(grid, lists[i].map(p => ({ cta: 'Read', ...p }))));
    view.querySelector('[data-stat="cards"]').textContent = all.length;
    view.querySelector('[data-stat="cores"]').textContent = all.filter(p => p.core).length;
    view.querySelector('[data-stat="sections"]').textContent = secs.length;
    initCardFx(view);
}

const scrollMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';

// Sticky section jump bar for card views: one chip per .ct-section heading, highlighted by scroll-spy.
let jumpSpy = null;
function setJumpBar(view) {
    const bar = document.getElementById('jump-bar');
    jumpSpy?.disconnect();
    const secs = view ? [...view.querySelectorAll('.ct-section')] : [];
    bar.hidden = secs.length < 2;
    if (bar.hidden) { bar.innerHTML = ''; return; }
    bar.innerHTML = `<div class="jb-track">${secs.map((s, i) =>
        `<button type="button" class="jb-chip" data-i="${i}"><span>${String(i + 1).padStart(2, '0')}</span>${escapeHtml(s.querySelector('.ct-title')?.textContent || `Section ${i + 1}`)}</button>`).join('')}</div>`;
    const chips = [...bar.querySelectorAll('.jb-chip')], track = bar.firstElementChild;
    const mark = i => chips.forEach((c, j) => {
        c.classList.toggle('is-active', i === j);
        if (i === j) { c.setAttribute('aria-current', 'true'); track.scrollTo({ left: c.offsetLeft - track.offsetLeft - 16, behavior: scrollMotion() }); }
        else c.removeAttribute('aria-current');
    });
    bar.onclick = e => {
        const c = e.target.closest('.jb-chip');
        if (c) secs[c.dataset.i].scrollIntoView({ behavior: scrollMotion() });
    };
    // Current = the last section whose top has passed ~35% of the screen (the first one before that).
    // The observer only says when a section crosses that line; the rects decide which one is current.
    let cur = -1;
    const spy = () => {
        const line = innerHeight * 0.35;
        const i = Math.max(0, secs.findLastIndex(s => s.getBoundingClientRect().top <= line));
        if (i !== cur) { cur = i; mark(i); }
    };
    jumpSpy = new IntersectionObserver(spy, { rootMargin: '0px 0px -65% 0px' });
    secs.forEach(s => jumpSpy.observe(s));
    spy();
}

// Display one hand-built card view (Coding, Blog Dissections, Research Papers) and highlight its sidebar entry
async function showCardView(viewId, catName, render, section) {
    currentFilePath = '';
    setQuickReviseVisible(false);

    document.getElementById('home-view').style.display = 'none';
    document.getElementById('reader-view').style.display = 'none';
    document.getElementById('search-view').style.display = 'none';
    document.getElementById('error-view').style.display = 'none';
    document.getElementById('author-view').style.display = 'none';
    document.getElementById('projects-view').style.display = 'none';
    hideCardViews(viewId);
    document.getElementById('sidebar-tree-container').style.display = 'none';

    document.querySelectorAll('.tree-file').forEach(el => {
        el.className = 'tree-file flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
    });

    const catBtns = document.querySelectorAll('.cat-btn');
    catBtns.forEach(btn => {
        if (btn.dataset.category === catName) {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg bg-primary-container text-on-primary-container font-medium transition-all text-left";
        } else {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors text-left";
        }
    });
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 text-on-surface-variant hover:bg-surface-container-high rounded-lg transition-colors';

    await render(section);

    document.getElementById('progress-bar').style.width = '0%';
    // `section` (from #dissections/2, #papers/1) jumps to that group instead of the top
    const view = document.getElementById(viewId);
    setJumpBar(view);
    const week = /^w\d+$/.test(section) ? section.slice(1) - 1 : null; // #system-design/w2 → week 2; a bare number there is a day page
    const target = section != null && view.querySelectorAll('.ct-section')[week ?? section];
    if (target) target.scrollIntoView({ behavior: scrollMotion() });
    else window.scrollTo({ top: 0, behavior: scrollMotion() });
}


// Every card view, keyed by its hash (#coding, #dissections/2 …). The element id is `<key>-view`.
const CARD_VIEWS = {
    coding: { cat: 'Coding', render: () => renderCodingView() },
    dissections: { cat: 'Engineering Blog Dissections', render: section => { renderDissectionsView(); openDissectionStoryLink(section); } },
    papers: { cat: 'Research Papers', render: section => { renderPapersView(); openPaperStoryLink(section); } },
    ...Object.fromEntries(Object.entries(SECTION_VIEWS).map(([k, v]) => [k, { cat: v.cat, render: () => renderSectionView(k) }])),
    // #system-design = 49-day calendar, #system-design/22-url-shortener (or /22) = day 22, #system-design/w2 = week 2 of the calendar
    'system-design': { cat: 'System Design', render: section => window.SDDays?.show(document.getElementById('system-design-view'), section) },
    // #deep-dives = stack map, #deep-dives/3 = layer 4, #deep-dives/<topic id> = that code trace
    'deep-dives': { cat: 'Deep Dives', render: section => window.DeepDives?.show(document.getElementById('deep-dives-view'), section) }
};
function hideCardViews(except) {
    Object.keys(CARD_VIEWS).forEach(k => { const id = k + '-view'; document.getElementById(id).style.display = id === except ? 'block' : 'none'; });
    if (!except) setJumpBar(null);
}

// Initialize App
document.addEventListener('DOMContentLoaded', () => {
    setupTheme();
    setupEventListeners();
    loadStructure();
});

// Mermaid is 700+ KB, so it loads with the first diagram. A failed load is retried on the next page.
let mermaidReady = null;
function loadMermaid() {
    return mermaidReady ||= new Promise((resolve, reject) => {
        const s = document.createElement('script');
        s.src = 'https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js';
        s.onload = () => { mermaid.initialize(mmCfg(document.documentElement.classList.contains('dark'))); resolve(); };
        s.onerror = () => { mermaidReady = null; s.remove(); reject(new Error('Mermaid failed to load')); };
        document.head.append(s);
    });
}

// Set up dark / light themes
function setupTheme() {
    const themeToggleBtn = document.getElementById('theme-toggle-btn');

    // Set initial state
    updateThemeToggleButton();

    const applyTheme = (newTheme) => {
        document.documentElement.classList.toggle('dark', newTheme === 'dark');
        document.documentElement.classList.toggle('light', newTheme !== 'dark');
        try { localStorage.setItem('theme', newTheme); } catch (e) { }
        if (window.mermaid) {
            mermaid.initialize(window.mmCfg ? mmCfg(newTheme === 'dark') : { theme: newTheme === 'dark' ? 'dark' : 'default' });
        }
        updateThemeToggleButton();
    };

    themeToggleBtn.addEventListener('click', () => {
        themeToggleBtn.classList.remove('pulled');
        void themeToggleBtn.offsetWidth; // restart the pull animation on rapid clicks
        themeToggleBtn.classList.add('pulled');
        const newTheme = document.documentElement.classList.contains('dark') ? 'light' : 'dark';

        const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (!document.startViewTransition || reduceMotion) return applyTheme(newTheme);

        // Switch at the bottom of the pull, then spread the new theme out from the bulb as a circle
        setTimeout(() => {
            const r = themeToggleBtn.querySelector('.cord-bulb').getBoundingClientRect();
            const x = r.left + r.width / 2, y = r.top + r.height / 2;
            const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
            document.startViewTransition(() => applyTheme(newTheme)).ready.then(() => {
                document.documentElement.animate(
                    { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
                    { duration: 900, easing: 'cubic-bezier(.76,0,.24,1)', pseudoElement: '::view-transition-new(root)' }
                );
            });
        }, 300);
    });
}

function updateThemeToggleButton() {
    const themeToggleBtn = document.getElementById('theme-toggle-btn');
    const isDark = document.documentElement.classList.contains('dark');
    themeToggleBtn.setAttribute('aria-pressed', String(isDark));
}

// Set up Event Listeners
function setupEventListeners() {
    // Mobile Menu Toggle
    const menuToggle = document.getElementById('menu-toggle-btn');
    const sidebar = document.getElementById('sidebar');
    const overlay = document.getElementById('sidebar-overlay');

    const pathsToggle = document.getElementById('paths-toggle');
    const setPathsOpen = open => { sidebar.classList.toggle('paths-open', open); pathsToggle.setAttribute('aria-expanded', open); };
    menuToggle.addEventListener('click', (e) => {
        const opening = sidebar.classList.toggle('-translate-x-full') === false;
        overlay.classList.toggle('hidden');
        if (opening) {
            // show the current path's name on the collapsed row, then jump the list to the lesson being read
            setPathsOpen(false);
            document.getElementById('paths-toggle-name').textContent = sidebar.querySelector('.cat-btn.bg-primary-container .font-label')?.textContent || 'Choose a path';
            requestAnimationFrame(() => sidebar.querySelector('.tree-file.active')?.scrollIntoView({ block: 'center' }));
        }
        e.stopPropagation();
    });
    pathsToggle.addEventListener('click', e => { e.stopPropagation(); setPathsOpen(!sidebar.classList.contains('paths-open')); });

    // Close mobile menu on clicking overlay
    overlay.addEventListener('click', () => {
        sidebar.classList.add('-translate-x-full');
        overlay.classList.add('hidden');
    });

    // Handle browser navigation (back/forward)
    window.addEventListener('hashchange', handleRouting);
    // BMC's iframe panel is often blocked by their Cloudflare check (X-Frame-Options), so the cup opens the page in a tab
    document.addEventListener('click', e => {
        if (!e.target.closest('#bmc-wbtn')) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        window.open('https://buymeacoffee.com/joevar', '_blank', 'noopener');
    }, true);

    // Handle Live Search
    const searchInput = document.getElementById('search-input');
    searchInput.addEventListener('input', (e) => {
        handleSearch(e.target.value);
    });
    // ⌘K / Ctrl+K focuses search, as the header hint promises
    document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); searchInput.focus(); }
    });

    // Close mobile menu when links are clicked inside sidebar
    sidebar.addEventListener('click', (e) => {
        if (e.target.closest('.tree-file') || e.target.closest('a') || e.target.closest('button')) {
            sidebar.classList.add('-translate-x-full');
            overlay.classList.add('hidden');
        }
    });

    // Handle scroll progress and scroll-to-top button
    const scrollTopBtn = document.getElementById('scroll-top-btn');
    window.addEventListener('scroll', () => {
        // Progress Bar
        const totalHeight = document.documentElement.scrollHeight - window.innerHeight;
        if (totalHeight > 0) {
            const progress = (window.scrollY / totalHeight) * 100;
            document.getElementById('progress-bar').style.width = `${progress}%`;
        } else {
            document.getElementById('progress-bar').style.width = '0%';
        }

        // Scroll to top visibility
        if (window.scrollY > window.innerHeight) {
            scrollTopBtn.classList.add('visible');
        } else {
            scrollTopBtn.classList.remove('visible');
        }
    });

    scrollTopBtn.addEventListener('click', () => {
        window.scrollTo({ top: 0, behavior: scrollMotion() });
    });

    // Intercept relative markdown link clicks to navigate within the SPA
    document.getElementById('markdown-content').addEventListener('click', (e) => {
        const link = e.target.closest('a');
        if (!link) return;

        const href = link.getAttribute('href');
        if (!href) return;

        // Handle local page anchor links (prevent changing SPA route hash)
        if (href.startsWith('#')) {
            const anchor = decodeURIComponent(href.substring(1));
            const targetElement = document.getElementById(anchor) || document.getElementById(anchor.replace(/-+/g, '-')); // GitHub writes "A & B" as a--b, our heading ids as a-b
            if (!targetElement) return; // not an in-page anchor: an SPA route (lesson nav, Next button), let the hash change
            e.preventDefault();
            targetElement.scrollIntoView({ behavior: 'smooth' });
            return;
        }

        // Skip external or mailto links
        if (href.startsWith('http://') || href.startsWith('https://') || href.startsWith('mailto:')) {
            return;
        }

        // Prevent default normal page navigation
        e.preventDefault();

        // Resolve relative path against current file
        const resolved = resolveRelativePath(currentFilePath, href);
        navigateToResolvedPath(resolved);
    });

    // Selection Handling for ChatGPT Tooltip
    const chatgptTooltip = document.getElementById('chatgpt-tooltip');
    let selectedText = '';

    function handleTextSelection() {
        const selection = window.getSelection();
        const text = selection.toString().trim();

        if (!text) {
            chatgptTooltip.classList.remove('visible');
            selectedText = '';
            return;
        }

        // Only show tooltip in content pages (within markdown-content)
        const markdownContent = document.getElementById('markdown-content');
        if (!markdownContent || !selection.anchorNode || !markdownContent.contains(selection.anchorNode)) {
            chatgptTooltip.classList.remove('visible');
            selectedText = '';
            return;
        }

        selectedText = text;

        // Position the tooltip above the selected text
        try {
            const range = selection.getRangeAt(0);
            const rect = range.getBoundingClientRect();

            // Check if selection bounding box is valid
            if (rect.width > 0 && rect.height > 0) {
                chatgptTooltip.style.left = `${rect.left + rect.width / 2}px`;
                chatgptTooltip.style.top = `${rect.top - 48}px`; // 48px above top of selection
                chatgptTooltip.classList.add('visible');
            } else {
                chatgptTooltip.classList.remove('visible');
            }
        } catch (e) {
            chatgptTooltip.classList.remove('visible');
        }
    }

    document.addEventListener('mouseup', () => {
        // Delay slightly to ensure selection state is fully updated
        setTimeout(handleTextSelection, 10);
    });

    document.addEventListener('keyup', (e) => {
        // Update selection on arrow keys navigation
        if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Shift'].includes(e.key)) {
            handleTextSelection();
        } else if (e.key === 'Escape') {
            chatgptTooltip.classList.remove('visible');
            window.getSelection().removeAllRanges();
        }
    });

    // Prevent clearing selection immediately when clicking the tooltip itself
    chatgptTooltip.addEventListener('mousedown', (e) => {
        e.preventDefault();
    });

    chatgptTooltip.addEventListener('click', (e) => {
        const btn = e.target.closest('button[data-mode]');
        if (!btn || !selectedText) return;
        openChatGPT(btn.dataset.mode, selectedText);
        window.getSelection().removeAllRanges();
        chatgptTooltip.classList.remove('visible');
    });

    // Study floating button + menu
    const studyToggle = document.getElementById('study-fab-toggle');
    const studyMenu = document.getElementById('study-menu');
    studyToggle.addEventListener('click', () => setStudyMenuOpen(studyMenu.hidden));
    studyMenu.addEventListener('click', (e) => {
        const item = e.target.closest('button[role="menuitem"]');
        if (!item) return;
        setStudyMenuOpen(false);
        if (item.dataset.action === 'revise-next') quickRevise();
        else openChatGPT(item.dataset.mode);
    });
    studyMenu.addEventListener('keydown', (e) => {
        const items = [...studyMenu.querySelectorAll('[role="menuitem"]')];
        const i = items.indexOf(document.activeElement);
        if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length].focus(); }
        if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !studyMenu.hidden) { setStudyMenuOpen(false); studyToggle.focus(); }
    });
    document.addEventListener('click', (e) => {
        if (!studyMenu.hidden && !e.target.closest('#quick-revise-btn')) setStudyMenuOpen(false);
    });

    // Handle page completion toggle button
    const donePageBtn = document.getElementById('mark-done-page-btn');
    if (donePageBtn) {
        donePageBtn.addEventListener('click', () => {
            if (currentFilePath) {
                toggleFileCompletion(currentFilePath);
            }
        });
    }
}

// Select learning path category in sidebar
function selectCategory(categoryName) {
    const cat = categories.find(c => c.name === categoryName);
    if (!cat) return;

    activeCategory = categoryName;

    // Reset About the Author link styles
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 text-on-surface-variant hover:bg-surface-container-high rounded-lg transition-colors';

    // Highlight active category tab in sidebar
    const catBtns = document.querySelectorAll('.cat-btn');
    catBtns.forEach(btn => {
        if (btn.dataset.category === categoryName) {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg bg-primary-container text-on-primary-container font-medium transition-all text-left";
        } else {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors text-left";
        }
    });

    // Filter filesTree and render sidebar files navigation
    const targetNode = filesTree.find(node => node.name === cat.dir);
    if (targetNode && targetNode.children) {
        const visibleChildren = filterVisibleFolders(targetNode.children, cat.visibleFolders);
        renderSidebar(visibleChildren, document.getElementById('sidebar-menu'), cat.dir);
    } else {
        document.getElementById('sidebar-menu').innerHTML = `
                    <div class="p-2 text-on-surface-variant/60 text-xs">
                        No resources found in this path.
                    </div>
                `;
    }
    updateCategoryProgress();
}

// Navigate dynamically to the first file of a category via URL hash
function navigateToCategory(categoryName) {
    const cat = categories.find(c => c.name === categoryName);
    if (!cat) return;

    if (cat.locked) {
        showToast(`The ${cat.name} path is currently locked.`, 'warning');
        return;
    }

    if (cat.customView || cat.cardView) {
        window.location.hash = cat.customView || cat.cardView;
        return;
    }

    const targetNode = filesTree.find(node => node.name === cat.dir);
    if (targetNode && targetNode.children) {
        const visibleChildren = filterVisibleFolders(targetNode.children, cat.visibleFolders);
        const firstFile = findFirstFile(visibleChildren);
        if (firstFile) {
            window.location.hash = toHash(firstFile.path);
        }
    }
}

// Learn mega-menu: sections on the left (categories with a blurb), the hovered section's parts on
// the right. Built from `categories` + structure.json, so new folders and unlocks appear on their own.
function learnMenuParts(cat) {
    if (cat.customView === 'projects') return mlProjects.map(p => ({ label: p.title, hash: toHash(p.link) }));
    if (cat.customView === 'dissections') return dissectionSections.map((d, i) => ({ label: d.title, sub: `${d.posts.length} write-ups`, hash: `dissections/${i}` }));
    if (cat.customView === 'papers') return paperDomains.map((d, i) => ({ label: d.title, sub: `${d.papers.length} papers`, hash: `papers/${i}` }));
    if (cat.customView === 'system-design') return ['Basics: foundations and traffic', 'Basics: speed and data', 'Basics: distributed building blocks', 'Classics', 'Media and collaboration', 'Geo and pipelines', 'Hard mode'].map((w, i) => ({ label: `Week ${i + 1} · ${w}`, sub: `Days ${i * 7 + 1}–${i * 7 + 7}`, hash: `system-design/w${i + 1}` }));
    if (cat.customView === 'deep-dives') return (window.DeepDives?.layers || []).map((l, i) => ({ label: l.title, sub: `${l.topics.length} deep dives`, hash: `deep-dives/${i}` }));
    const view = cat.customView || cat.cardView, secs = SECTION_VIEWS[view]?.sections;
    if (secs) return secs.map((d, i) => ({ label: d.title, sub: (n => `${n} lesson${n === 1 ? "" : "s"}`)(sectionItems(d).length), hash: `${view}/${i}` }));
    if (view === 'coding') return [{ label: 'ML & GenAI coding', hash: 'coding' }, { label: 'Core interview skills', hash: 'coding' }];
    const node = filesTree.find(n => n.name === cat.dir);
    return (node?.children || []).filter(n => n.type === 'directory').map(n => {
        const [label, sub] = (cat.labels?.[n.name] || n.name).replace(/^\d+\.\s*/, '').split(' - ');
        const files = n.children || [];
        const entry = files.find(f => f.type === 'file' && /learning-plan\.md$/i.test(f.path)) || findFirstFile(files);
        const soon = cat.locked || (cat.visibleFolders && !cat.visibleFolders.includes(n.name));
        return { label, sub, soon, hash: !soon && entry ? toHash(entry.path) : '' };
    }).sort((a, b) => a.soon - b.soon); // live parts first
}

function renderLearnMenu() {
    const menu = document.getElementById('learn-menu');
    if (!menu) return;
    // Explore: one heading per group (Learn / Design / Read / Practice); the blurb shows on the right
    const learn = MENU_GROUPS.flatMap(g => categories.filter(c => c.group === g));
    const section = c => `<button type="button" role="menuitem" class="nm-section${c.locked ? ' is-soon' : ''}" data-i="${learn.indexOf(c)}">`
        + `<span class="material-symbols-outlined">${c.locked ? 'lock' : c.icon}</span><span><strong>${c.name}</strong></span></button>`;
    menu.innerHTML = `<div class="nm-left">${MENU_GROUPS.map(g => `<p class="nm-label">${g}</p>`
        + learn.filter(c => c.group === g).map(section).join('')).join('')}</div><div class="nm-right"></div>`;
    const right = menu.querySelector('.nm-right');

    const show = btn => {
        const cat = learn[btn.dataset.i];
        menu.querySelectorAll('.nm-section').forEach(b => b.classList.toggle('is-active', b === btn));
        const parts = learnMenuParts(cat);
        right.innerHTML = `<p class="nm-blurb">${cat.blurb}</p><p class="nm-label">${cat.locked ? 'Coming soon' : 'Inside'}</p>`
            + (parts.length ? parts.map(p => `<button type="button" role="menuitem" class="nm-part${p.soon ? ' is-soon' : ''}"${p.hash ? ` data-hash="${p.hash}"` : ' aria-disabled="true"'}>`
                + `<strong>${p.label}</strong>${p.sub ? `<small>${p.sub}</small>` : ''}${p.soon ? '<em>Soon</em>' : ''}</button>`).join('')
                : `<p class="nm-empty">${cat.blurb}. We're writing it now.</p>`)
            + (cat.locked ? '' : `<button type="button" role="menuitem" class="nm-open" data-cat="${btn.dataset.i}">Open ${cat.name} <span class="material-symbols-outlined">arrow_forward</span></button>`);
    };
    const close = () => document.activeElement?.blur();

    menu.addEventListener('mouseover', e => { const b = e.target.closest('.nm-section'); if (b && !b.classList.contains('is-active')) show(b); });
    menu.addEventListener('focusin', e => { const b = e.target.closest('.nm-section'); if (b) show(b); });
    menu.addEventListener('click', e => {
        const b = e.target.closest('button');
        if (!b || b.getAttribute('aria-disabled')) return;
        if (b.dataset.hash) window.location.hash = b.dataset.hash;
        else navigateToCategory(learn[b.dataset.i ?? b.dataset.cat].name);
        close();
    });
    // Arrows: up/down within a column, right/left between the two columns
    menu.addEventListener('keydown', e => {
        const col = e.target.closest('.nm-left, .nm-right');
        if (!col) return;
        const items = [...col.querySelectorAll('button')], i = items.indexOf(e.target);
        let next;
        if (e.key === 'ArrowDown') next = items[(i + 1) % items.length];
        else if (e.key === 'ArrowUp') next = items[(i - 1 + items.length) % items.length];
        else if (e.key === 'ArrowRight' && col === menu.firstElementChild) next = right.querySelector('button');
        else if (e.key === 'ArrowLeft' && col === right) next = menu.querySelector('.nm-section.is-active');
        else if (e.key === 'Escape') return close();
        if (next) { e.preventDefault(); next.focus(); }
    });
    show(menu.querySelector('.nm-section'));
}

// Restrict a directory's children to a named subset of subfolders (used while a category is
// only partially published). Non-directory entries (e.g. a top-level README) always pass through.
// With no allowlist given, all children pass through unchanged.
function filterVisibleFolders(children, visibleFolders) {
    if (!visibleFolders) return children;
    return children.filter(n => n.type !== 'directory' || visibleFolders.includes(n.name));
}

// Recursive search for the first readable markdown file in category children
function findFirstFile(nodes) {
    // 1. Search for a readme file recursively
    const readme = findReadmeRecursively(nodes);
    if (readme) return readme;

    // 2. If no readme, return the first file we encounter
    return findFirstFileRecursively(nodes);
}

function findReadmeRecursively(nodes) {
    // First check current level
    const readme = nodes.find(n => n.type === 'file' && n.path.toLowerCase().endsWith('readme.md'));
    if (readme) return readme;

    // Then check subdirectories
    for (const n of nodes) {
        if (n.type === 'directory' && n.children) {
            const f = findReadmeRecursively(n.children);
            if (f) return f;
        }
    }
    return null;
}

function findFirstFileRecursively(nodes) {
    for (const n of nodes) {
        if (n.type === 'file') return n;
        if (n.type === 'directory' && n.children) {
            const f = findFirstFileRecursively(n.children);
            if (f) return f;
        }
    }
    return null;
}

// Resolve relative paths in links/images
function resolveRelativePath(basePath, relativePath) {
    relativePath = decodeURIComponent(relativePath);

    const parts = basePath.split('/');
    parts.pop(); // Remove filename to get parent dir

    const relParts = relativePath.split('/');
    for (const part of relParts) {
        if (part === '.' || part === '') {
            continue;
        } else if (part === '..') {
            parts.pop();
        } else {
            parts.push(part);
        }
    }
    return parts.join('/');
}

// Route internal link click to dynamic routing hash
function navigateToResolvedPath(resolvedPath) {
    const exactFile = flattenedFiles.find(f => f.path === resolvedPath);
    if (exactFile) {
        window.location.hash = toHash(resolvedPath);
        return;
    }

    // Fallbacks for folders
    const readmeAlternatives = [
        resolvedPath + '/readme.md',
        resolvedPath + '/README.md',
        resolvedPath + '/Readme.md',
        resolvedPath + '/index.html'
    ];

    for (const rPath of readmeAlternatives) {
        const readmeFile = flattenedFiles.find(f => f.path === rPath);
        if (readmeFile) {
            window.location.hash = toHash(rPath);
            return;
        }
    }

    const dirPrefix = resolvedPath.endsWith('/') ? resolvedPath : resolvedPath + '/';
    const childFile = flattenedFiles.find(f => f.path.startsWith(dirPrefix));
    if (childFile) {
        window.location.hash = toHash(childFile.path);
        return;
    }

    console.warn(`Could not resolve route for: ${resolvedPath}`);
    window.location.hash = toHash(resolvedPath);
}

// Fetch structure.json and load app index
async function loadStructure() {
    try {
        const response = await fetch('structure.json');
        if (!response.ok) throw new Error('Failed to fetch structure index');
        filesTree = await response.json();

        flattenTree(filesTree);
        calculateStats();
        populateLearnStats();
        renderLearnMenu();

        // Select first category by default
        selectCategory('AI Infrastructure Engineer');

        handleRouting();
    } catch (err) {
        console.error('Error initializing structure:', err);
        document.getElementById('sidebar-menu').innerHTML = `
                    <div class="p-2 text-error text-xs font-semibold">
                        Failed to build resource navigation. Run the indexing script.
                    </div>
                `;
    }
}

// Short, readable URL hashes: "#infra/p1/mod-001-python-fundamentals/01-python-environment"
// instead of the URL-encoded file path. Derived from the path, so nothing to maintain.
const pathBySlug = new Map(), slugByPath = new Map();
// Hash for a file path: its short slug, or the encoded path if it has none.
function toHash(path) { return slugByPath.get(path) || encodeURIComponent(path); }
// slugFor lives in js/slug.js (shared with scripts/build-index.js).

// Flatten file nodes
function flattenTree(nodes) {
    for (const node of nodes) {
        if (node.type === 'file') {
            flattenedFiles.push(node);
            const slug = slugFor(node.path);
            // Two paths with one slug: neither gets it, both keep their long URL.
            if (pathBySlug.has(slug)) slugByPath.delete(pathBySlug.get(slug)), pathBySlug.set(slug, null);
            else pathBySlug.set(slug, node.path), slugByPath.set(node.path, slug);
        } else if (node.type === 'directory' && node.children) {
            flattenTree(node.children);
        }
    }
}

// Calculate dynamic repository stats
function calculateStats() {
    let lessonsCount = 0;
    let designsCount = 0;
    let projectsCount = 0;

    flattenedFiles.forEach(f => {
        const lowerPath = f.path.toLowerCase();
        if (lowerPath.includes('lesson') || lowerPath.includes('lecture')) lessonsCount++;
        else if (lowerPath.includes('system design') || lowerPath.includes('mlsd')) designsCount++;
        else if (lowerPath.includes('project')) projectsCount++;
    });

    stats.lessons = lessonsCount || '15+';
    stats.designs = designsCount || '50+';
    stats.projects = projectsCount || '5+';

    // Inject count values into dashboard cards
    const projectsDesc = document.getElementById('projects-desc');
    if (projectsDesc) {
        projectsDesc.innerText = `From RAG pipelines to fine-tuning Llama-3, build end-to-end production examples. (${stats.projects} ready projects)`;
    }
    const designsDesc = document.getElementById('designs-desc');
    if (designsDesc) {
        designsDesc.innerText = `Design scalable architectures for recommendation engines and large-scale vector search. (${stats.designs} modules)`;
    }
}

// mod-005-docker-containers -> "05 · Docker Containers"
// project-101-llm-serving-platform -> "101 · LLM Serving Platform"
const ACRONYMS = { ml: 'ML', api: 'API', apis: 'APIs', sql: 'SQL', gpu: 'GPU', llm: 'LLM', cuda: 'CUDA', mlops: 'MLOps', rag: 'RAG', ci: 'CI', cd: 'CD', k8s: 'K8s' };
function prettyModule(n) {
    const m = n.match(/^(?:mod|project)-(\d+)-(.*)$/);
    return m ? `${m[1].replace(/^0+(?=\d{2})/, '')} · ${m[2].split('-').map(w => ACRONYMS[w] || w[0].toUpperCase() + w.slice(1)).join(' ')}` : n;
}

const FOLDER_LABELS = { 'lecture-notes': 'Lessons', exercises: 'Build Labs', 'build-lab': 'Build Lab', quizzes: 'Quiz' };
// "Lecture 01: Docker Fundamentals" -> "01 · Docker Fundamentals"
function prettyLesson(n) {
    const m = n.match(/^(?:Lecture|Lesson|Exercise)\s+(\d+)\s*[:.-]\s*(.*)$/i);
    return m ? `${m[1].padStart(2, '0')} · ${m[2]}` : n;
}

// Mission outline: when a phase's *-learning-plan.md lists a course "path", the phase shows
// Start here → Mission → module (Overview, Lessons, Exercises, Quiz) → Project, in learning order,
// instead of the raw folder tree. Cheat sheets stay reachable at the bottom.
async function renderMissionOutline(phaseNode, container, phasePath) {
    const depth = phasePath.split('/').length + 1;
    const plan = flattenedFiles.find(f => f.path.startsWith(phasePath + '/') && f.path.split('/').length === depth && /learning-plan\.md$/.test(f.path));
    if (!plan || !window.LessonUI?.courseSteps) return;
    const steps = await LessonUI.courseSteps(plan.path);
    if (!steps.length || !container.isConnected) return;
    const titles = steps.titles || [];
    const bare = n => prettyLesson(n).replace(/^\d+ · /, '');
    const projectName = n => n.replace(/^\d+\.\d+:\s*(README\s*-\s*)?/i, '').replace(/^Project \d+:\s*/i, '');
    // an Arena-only project names itself after its folder: project-01-simple-model-api → Simple Model API
    const folderName = m => m.replace(/^project-\d+-/, '').split('-').map(w => /^(api|ml|llm|sql|gpu)$/.test(w) ? w.toUpperCase() : w[0].toUpperCase() + w.slice(1)).join(' ');
    const page = (s, i) => ({ type: 'file', path: s.path, name:
        s.kind === 'Module' ? 'Overview' : s.kind === 'Quiz' ? 'Quiz' : s.kind === 'Primer' ? bare(s.name)
        : s.kind === 'Project' ? (i === 0 && s.of > 1 ? 'Brief' : projectName(s.name)) : `${s.kind}${s.of > 1 ? ' ' + s.n : ''} · ${bare(s.name)}` });
    const child = (dir, names) => names.reduce((n, name) => n?.children?.find(c => c.name === name), dir);
    const missions = [];
    for (const s of steps) {
        const m = missions[s.mission - 1] ||= { groups: [], final: s.final };
        let g = m.groups.at(-1);
        if (!g || g.module !== s.module) m.groups.push(g = { module: s.module, kind: s.kind, steps: [] });
        g.steps.push(s);
    }
    const nodes = [{ type: 'file', path: plan.path, name: 'Start here: Phase plan' }];
    const moduleNo = {}; // modules are numbered in learning order, not by folder name (mod-004 is the 2nd module you take); a module split across missions keeps one number
    missions.forEach((m, i) => { let stage = 0;
        const solo = m.final && m.groups.length === 1 && m.groups[0].steps.length === 1 && m.groups[0].steps[0];
        if (solo) return nodes.push({ type: 'file', path: solo.path, name: `Final Project · ${solo.name.split(": ")[0]}`, icon: 'emoji_events' }); // a one-page final project is the game itself: one click enters it
        nodes.push({
        type: 'directory', name: `mission-${i + 1}`, icon: m.final ? 'emoji_events' : 'flag',
        label: `${m.final ? 'Final Project' : `Mission ${i + 1}`}${titles[i] ? ' · ' + titles[i] : ''}`,
        files: m.groups.flatMap(g => g.steps.map(s => s.path)),
        children: m.groups.map(g => {
            if (g.kind === 'Primer') return page(g.steps[0]);
            const isProject = g.kind === 'Project';
            const kids = g.steps.map(page);
            const code = isProject && child(phaseNode, ['projects', g.module])?.children.filter(c => c.type === 'directory');
            if (code?.length) kids.push({ type: 'directory', name: 'code', label: 'Code & configs', icon: 'code', children: code });
            return { type: 'directory', name: g.module, icon: isProject ? 'construction' : 'folder', files: g.steps.map(s => s.path),
                label: isProject ? `${m.final ? `Stage ${++stage}` : 'Project'} · ${/arena/i.test(g.steps[0].name) ? folderName(g.module) : projectName(g.steps[0].name)}` : `${moduleNo[g.module] ||= Object.keys(moduleNo).length + 1} · ${prettyModule(g.module).replace(/^\d+ · /, '')}`, children: kids };
        })
    }); });
    const sheets = child(phaseNode, ['resources', 'cheat-sheets']); // only cheat sheets; reading lists/tools/README stay out of the sidebar
    if (sheets) nodes.push({ ...sheets, label: 'Cheat sheets', icon: 'menu_book' });
    const prep = child(phaseNode, ['resources', 'interview-prep']);
    if (prep) nodes.push({ ...prep, label: 'Interview prep', icon: 'record_voice_over' });
    renderSidebar(nodes, container, phasePath);
    if (currentFilePath) highlightActiveFileInSidebar(currentFilePath);
}

// Render recursive tree sidebar navigation
function renderSidebar(nodes, container, parentPath = '') {
    container.innerHTML = '';
    const wrapper = document.createElement('div');
    wrapper.className = "space-y-1";

    nodes.forEach(node => {
        const item = document.createElement('div');
        item.className = 'tree-node';

        const currentPath = parentPath ? `${parentPath}/${node.name}` : node.name;

        if (node.type === 'directory') {
            if (node.name.startsWith('Phase ') || node.name === 'Introduction') {
                const isThisPhaseActive = currentFilePath && currentFilePath.startsWith(currentPath);
                const isDefaultExpanded = (node.name === 'Introduction' || (node.name.includes('Phase 1') && (!currentFilePath || !currentFilePath.startsWith('AI Infrastructure Engineer'))));
                const isExpanded = isThisPhaseActive || isDefaultExpanded;

                const headerDiv = document.createElement('div');
                headerDiv.className = 'sidebar-section-header px-2 py-3 mt-4 text-xs font-bold uppercase tracking-wider text-primary border-b border-outline-variant/30 mb-2 first:mt-0 select-none cursor-pointer flex items-center justify-between hover:text-primary transition-all';
                headerDiv.innerHTML = `
                    <span>${node.name}</span>
                    <span class="material-symbols-outlined text-xs phase-chevron transition-transform">${isExpanded ? 'expand_more' : 'chevron_right'}</span>
                `;

                const childrenDiv = document.createElement('div');
                childrenDiv.className = `phase-container space-y-1 mt-1 ${isExpanded ? '' : 'hidden'}`;
                childrenDiv.dataset.phasepath = currentPath;

                headerDiv.addEventListener('click', (e) => {
                    e.preventDefault();
                    e.stopPropagation();

                    const wasHidden = childrenDiv.classList.contains('hidden');

                    document.querySelectorAll('.phase-container').forEach(container => {
                        container.classList.add('hidden');
                        const header = container.previousElementSibling;
                        if (header) {
                            const chevron = header.querySelector('.phase-chevron');
                            if (chevron) chevron.innerText = 'chevron_right';
                        }
                    });

                    if (wasHidden) {
                        childrenDiv.classList.remove('hidden');
                        const chevron = headerDiv.querySelector('.phase-chevron');
                        if (chevron) chevron.innerText = 'expand_more';
                    }
                });

                item.appendChild(headerDiv);
                item.appendChild(childrenDiv);

                renderSidebar(node.children, childrenDiv, currentPath);
                renderMissionOutline(node, childrenDiv, currentPath); // async: swaps in missions when the phase plan lists a course path
            } else {
                const folderDiv = document.createElement('div');
                folderDiv.className = 'tree-folder select-none flex items-center justify-between gap-md p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
                folderDiv.dataset.folderpath = currentPath;
                if (node.files) folderDiv._files = node.files; // mission-outline groups count their own pages

                const isModFolder = node.name.startsWith('mod-') || !!node.files; // node.files: mission-outline groups list their own pages
                let isAllCompleted = false;
                let labelStyle = '';
                let bellStyle = 'hidden';
                let modTotal = 0, modDone = 0;

                if (isModFolder) {
                    const descendantFiles = node.files ? flattenedFiles.filter(f => node.files.includes(f.path)) : flattenedFiles.filter(f => f.path.startsWith(currentPath + '/'));
                    isAllCompleted = descendantFiles.length > 0 && descendantFiles.every(f => completedFiles.has(f.path));
                    modTotal = descendantFiles.length;
                    modDone = descendantFiles.filter(f => completedFiles.has(f.path)).length;
                    labelStyle = isAllCompleted ? 'line-through opacity-60' : '';
                    bellStyle = isAllCompleted ? '' : 'hidden';
                }

                const bellHTML = isModFolder ? `
                            <span class="revise-bell-icon material-symbols-outlined text-md text-amber-500 dark:text-amber-400 hover:scale-110 transition-transform cursor-pointer flex-shrink-0 ${bellStyle} ml-1" title="Revise Now">notifications</span>
                        ` : '';

                folderDiv.innerHTML = `
                            <div class="flex items-center gap-2 overflow-hidden flex-1">
                                <span class="material-symbols-outlined text-md text-on-surface-variant/80 flex-shrink-0">${node.icon || 'folder'}</span>
                                <span class="folder-label whitespace-normal break-words text-left leading-tight ${labelStyle}">${escapeHtml(node.label || FOLDER_LABELS[node.name] || prettyModule(node.name))}</span>
                                ${isModFolder ? `<span class="mod-count">${modDone}/${modTotal}</span>` : ''}
                            </div>
                            <div class="flex items-center gap-2 flex-shrink-0">
                                ${bellHTML}
                                <span class="material-symbols-outlined text-xs tree-folder-chevron transition-transform flex-shrink-0">chevron_right</span>
                            </div>
                        `;

                const childrenDiv = document.createElement('div');
                childrenDiv.className = 'tree-children hidden pl-3 border-l border-outline-variant/40 ml-4 space-y-1 mt-1';

                folderDiv.addEventListener('click', (e) => {
                    childrenDiv.classList.toggle('hidden');
                    const chevron = folderDiv.querySelector('.tree-folder-chevron');
                    chevron.classList.toggle('rotate-90');
                    e.stopPropagation();
                });

                const bellIcon = folderDiv.querySelector('.revise-bell-icon');
                if (bellIcon) {
                    bellIcon.addEventListener('click', (e) => {
                        e.preventDefault();
                        e.stopPropagation();

                        // Find README file under this folder
                        let readmeFile = node.children.find(child => child.type === 'file' && child.path.toLowerCase().endsWith('readme.md'));
                        if (!readmeFile) {
                            const descendantFiles = flattenedFiles.filter(f => f.path.startsWith(currentPath + '/'));
                            readmeFile = descendantFiles.find(f => f.path.toLowerCase().endsWith('readme.md'));
                        }

                        if (readmeFile) {
                            window.location.hash = toHash(readmeFile.path);
                        }
                    });
                }

                item.appendChild(folderDiv);
                item.appendChild(childrenDiv);

                renderSidebar(node.children, childrenDiv, currentPath);
            }
        } else {
            const fileLink = document.createElement('a');
            const isCompleted = completedFiles.has(node.path);

            fileLink.className = 'tree-file select-none flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
            fileLink.href = `#${toHash(node.path)}`;
            fileLink.dataset.filepath = node.path;

            const checkColor = isCompleted ? 'text-primary' : 'text-on-surface-variant/40';
            const labelStyle = isCompleted ? 'line-through opacity-60' : '';

            fileLink.innerHTML = `
                        <span class="mark-done-btn material-symbols-outlined text-md flex-shrink-0 mt-0.5 hover:text-primary transition-colors ${checkColor}">${isCompleted ? 'check_box' : 'check_box_outline_blank'}</span>
                        <span class="file-label whitespace-normal break-words text-left leading-tight ${labelStyle}">${prettyLesson(node.name)}</span>${node.icon ? `<span class="tree-card-icon material-symbols-outlined">${node.icon}</span>` : ''}
                    `;
            if (node.icon) fileLink.dataset.card = ''; // a page shown as a box, like the mission cards (the Final Project game)

            const checkBtn = fileLink.querySelector('.mark-done-btn');
            checkBtn.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                toggleFileCompletion(node.path);
            });

            fileLink.addEventListener('click', () => {
                document.querySelectorAll('.tree-file').forEach(el => {
                    el.className = 'tree-file select-none flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
                });
                fileLink.className = 'tree-file active select-none flex items-start gap-2 p-2 rounded-lg bg-primary-container text-on-primary-container font-medium transition-all cursor-pointer text-sm font-label';
            });

            item.appendChild(fileLink);
        }
        wrapper.appendChild(item);
    });
    container.appendChild(wrapper);
}

// Routing Handler
function handleRouting() {
    const hash = window.location.hash.substring(1);
    const searchInput = document.getElementById('search-input');
    // BMC floating cup: core pages only (Home, About)
    document.body.classList.toggle('cup-on', !hash || decodeURIComponent(hash) === 'README.md' || decodeURIComponent(hash) === 'about');

    if (hash && searchInput.value) {
        searchInput.value = '';
    }

    if (!hash || decodeURIComponent(hash) === 'README.md') {
        goHome();
        return;
    }

    const decodedPath = pathBySlug.get(hash) || decodeURIComponent(hash);

    // Links are still built from full paths; swap them for the short form in the address bar.
    if (slugByPath.has(decodedPath) && hash !== slugByPath.get(decodedPath)) {
        window.location.replace('#' + slugByPath.get(decodedPath));
        return;
    }

    // MLSD folders were renumbered (Trust & Safety 4→2); keep old links working.
    // Phase 2 GPU lessons 4-8 were merged into 4-7 (Dec 2026).
    const moved = decodedPath.replace('MLSD/4. Trust & Safety/', 'MLSD/2. Trust & Safety/')
        .replace(/(mod-07-gpu-computing\/)(04-distributed-training-fundamentals|05-multi-gpu-training-strategies|06-model-pipeline-parallelism|07-gpu-memory-management|08-advanced-gpu-optimization)(?=\.md$|$)/,
            (_, dir, old) => dir + { '04': '06-distributed-data-parallel', '05': '06-distributed-data-parallel', '06': '07-model-parallelism', '07': '04-gpu-memory-management', '08': '05-gpu-performance-profiling' }[old.slice(0, 2)]);
    if (moved !== decodedPath) {
        window.location.replace('#' + (pathBySlug.has(moved) ? moved : encodeURIComponent(moved)));
        return;
    }

    if (decodedPath === 'about') {
        showAuthorPage();
        return;
    }

    const PROJECT_SECTIONS = { builds: 'projects-builds', 'side-experiments': 'projects-side' };
    if (decodedPath === 'projects' || (decodedPath.startsWith('projects/') && PROJECT_SECTIONS[decodedPath.slice(9)])) {
        showProjectsView();
        const sec = PROJECT_SECTIONS[decodedPath.slice(9)];
        if (sec) requestAnimationFrame(() => document.getElementById(sec).scrollIntoView({ behavior: scrollMotion() }));
        return;
    }

    const [cardPath, cardSection] = decodedPath.split('/');
    const cv = CARD_VIEWS[cardPath];
    if (cv && (!cardSection || /^w?\d+$/.test(cardSection) || (/^(deep-dives|papers|dissections)$/.test(cardPath) && /^[a-z0-9-]+$/.test(cardSection)) || (cardPath === 'system-design' && /^(boss-\d+|\d+-[a-z0-9-]+)$/.test(cardSection)))) {
        showCardView(cardPath + '-view', cv.cat, cv.render, cardSection);
        return;
    }

    const prereq = phasePrereqFor(decodedPath);
    if (prereq) {
        showPhasePrereqModal(decodedPath, prereq);
        return;
    }

    loadFile(decodedPath);
}

// ── Phase prerequisite reminder: opening phase N before phase N-1 is done ──
const PHASE1_DIR = 'AI Infrastructure Engineer/Phase 1 - Core AI Infrastructure & Foundations';
const PHASE2_DIR = 'AI Infrastructure Engineer/Phase 2 - Advanced AI Infrastructure';
const PHASE3_DIR = 'AI Infrastructure Engineer/Phase 3 - LLM Inference & GPU Performance';
const PHASE_PREREQS = [
    { n: 2, dir: PHASE2_DIR, prev: PHASE1_DIR, key: 'phase2_prereq_ack',
      why: 'Phase 2 serves large language models on GPUs. It assumes you can already ship a model API with <b>Docker</b>, run it on <b>Kubernetes</b> and watch it with <b>Prometheus</b>.' },
    { n: 3, dir: PHASE3_DIR, prev: PHASE2_DIR, key: 'phase3_prereq_ack',
      why: 'Phase 3 makes LLM serving fast and cheap. It assumes you can already serve a model with <b>vLLM</b>, <b>fine-tune</b> it and run <b>GPUs on Kubernetes</b>.' },
];

function getPhaseProgress(dir) {
    const files = flattenedFiles.filter(f => f.path.startsWith(dir + '/'));
    const total = files.length;
    const completed = files.filter(f => completedFiles.has(f.path)).length;
    return { completed, total, pct: total ? Math.round((completed / total) * 100) : 0 };
}

function phasePrereqFor(decodedPath) {
    // Projects open straight away: they are shared as direct links (e.g. with recruiters). Lessons keep the reminder.
    const p = PHASE_PREREQS.find(x => decodedPath.startsWith(x.dir + '/') && !decodedPath.startsWith(x.dir + '/projects/'));
    if (!p) return null;
    try { if (localStorage.getItem(p.key) === 'true') return null; } catch (e) { }
    return getPhaseProgress(p.prev).pct < 100 ? p : null;
}

function showPhasePrereqModal(decodedPath, p) {
    const { completed, total, pct } = getPhaseProgress(p.prev);
    const modal = document.getElementById('phase2-prereq-modal');
    document.getElementById('p2g-from').textContent = `P${p.n - 1}`;
    document.getElementById('p2g-to').textContent = `P${p.n}`;
    document.getElementById('p2g-why').innerHTML = p.why;
    modal.querySelectorAll('.p2g-prev').forEach(el => { el.textContent = `Phase ${p.n - 1}`; });
    modal.querySelectorAll('.p2g-next').forEach(el => { el.textContent = `Phase ${p.n}`; });
    document.getElementById('p2g-back-label').textContent = `Review Phase ${p.n - 1}`;
    document.getElementById('p2g-go-label').textContent = `Start Phase ${p.n}`;
    const ring = document.getElementById('p2g-ring'), bar = document.getElementById('phase2-prereq-progress-bar');
    document.getElementById('phase2-prereq-progress-text').textContent = `${completed} / ${total} pages · ${pct}%`;
    document.getElementById('p2g-pct').textContent = `${pct}%`;
    ring.style.strokeDashoffset = 100; bar.style.width = '0%';
    modal.classList.remove('is-closing');
    modal.style.display = 'flex';
    requestAnimationFrame(() => requestAnimationFrame(() => { ring.style.strokeDashoffset = 100 - pct; bar.style.width = `${pct}%`; }));
    const go = document.getElementById('phase2-prereq-continue-btn');
    go.focus({ preventScroll: true });

    const close = then => {
        document.removeEventListener('keydown', onKey);
        modal.classList.add('is-closing');
        setTimeout(() => { modal.style.display = 'none'; modal.classList.remove('is-closing'); then(); }, 200);
    };
    const back = () => close(() => { window.location.hash = toHash(`${p.prev}/phase-${p.n - 1}-learning-plan.md`); });
    const onKey = e => { if (e.key === 'Escape') back(); };
    document.addEventListener('keydown', onKey);
    modal.onclick = e => { if (e.target === modal) back(); };
    document.getElementById('phase2-prereq-close').onclick = back;
    document.getElementById('phase2-prereq-back-btn').onclick = back;
    go.onclick = () => {
        try { localStorage.setItem(p.key, 'true'); } catch (e) { }
        close(() => loadFile(decodedPath));
    };
}

// Go home / Dashboard view
function goHome() {
    window.location.hash = '';
    currentFilePath = 'README.md';
    setQuickReviseVisible(false);

    document.getElementById('home-view').style.display = 'block';
    document.getElementById('reader-view').style.display = 'none';
    document.getElementById('search-view').style.display = 'none';
    document.getElementById('error-view').style.display = 'none';
    document.getElementById('author-view').style.display = 'none';
    document.getElementById('projects-view').style.display = 'none';
    hideCardViews();
    document.getElementById('sidebar-tree-container').style.display = 'none';

    document.querySelectorAll('.tree-file').forEach(el => {
        el.className = 'tree-file flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
    });

    // Reset active category buttons in sidebar
    activeCategory = null;
    document.querySelectorAll('.cat-btn').forEach(btn => {
        btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors text-left";
    });

    // Reset About the Author link styles
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 text-on-surface-variant hover:bg-surface-container-high rounded-lg transition-colors';

    document.getElementById('progress-bar').style.width = '0%';
}

// Display Author Page
function showAuthorPage() {
    currentFilePath = '';
    setQuickReviseVisible(false);

    document.getElementById('home-view').style.display = 'none';
    document.getElementById('reader-view').style.display = 'none';
    document.getElementById('search-view').style.display = 'none';
    document.getElementById('error-view').style.display = 'none';
    document.getElementById('author-view').style.display = 'block';
    document.getElementById('projects-view').style.display = 'none';
    hideCardViews();
    document.getElementById('sidebar-tree-container').style.display = 'none';

    // Reset files highlights
    document.querySelectorAll('.tree-file').forEach(el => {
        el.className = 'tree-file flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
    });

    // Highlight active category tab in sidebar
    const catBtns = document.querySelectorAll('.cat-btn');
    catBtns.forEach(btn => {
        btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors text-left";
    });

    // Highlight About the Author button in sidebar footer
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 bg-primary-container text-on-primary-container rounded-lg transition-colors';

    populateLearnStats();
    initAboutFx();

    document.getElementById('progress-bar').style.width = '0%';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Fills the "Learn with me" stat tiles on the About page from the live file tree, so the
// numbers track the content instead of going stale as lessons are added.
function populateLearnStats() {
    let modules = 0, projects = 0, agentLessons = 0;

    (function walk(nodes, path) {
        for (const node of nodes) {
            if (node.type === 'directory') {
                if (/^mod-\d+/.test(node.name)) modules++;
                if (/^project-\d+/.test(node.name)) projects++;
                walk(node.children || [], `${path}/${node.name}`);
            } else if (path.startsWith('/GenAI Atlas/Agents/Phase')) {
                agentLessons++;
            }
        }
    })(filesTree, '');

    const counts = { modules, projects, agents: agentLessons };
    document.querySelectorAll('[data-stat]').forEach(el => {
        if (counts[el.dataset.stat] !== undefined) el.textContent = counts[el.dataset.stat];
    });
}

// Hero search box and "Popular" chips reuse the header search.
const reduceHomeMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Hero cards drift toward the pointer; --mx/--my run -0.5..0.5 and each card scales them by its depth.
document.querySelectorAll('#hero-main, #about-hero').forEach(function heroParallax(hero) {
    if (reduceHomeMotion) return;
    hero.addEventListener('pointermove', (e) => {
        const r = hero.getBoundingClientRect();
        hero.style.setProperty('--mx', ((e.clientX - r.left) / r.width - 0.5).toFixed(3));
        hero.style.setProperty('--my', ((e.clientY - r.top) / r.height - 0.5).toFixed(3));
    });
    hero.addEventListener('pointerleave', () => { hero.style.setProperty('--mx', 0); hero.style.setProperty('--my', 0); });
});

// Hero terminals: type a session on a loop; the tab bar tracks the stage. Paused while hidden,
// since every typed character is a DOM mutation the Tailwind CDN observer rescans.
function typeTerminal(body, steps) {
    if (!body) return;
    const tabs = body.parentElement.querySelectorAll('.term-tabs b');
    const stage = (name) => tabs.forEach(t => t.classList.toggle('is-on', t.dataset.stage === name));
    const line = (cls, text) => { const el = document.createElement('span'); el.className = cls; el.textContent = text; body.appendChild(el); return el; };
    if (reduceHomeMotion) {
        steps.forEach(([, cmd, out]) => { line('cmd', cmd); line('out', out); });
        stage(steps[steps.length - 1][0]);
        return;
    }
    const wait = (ms) => new Promise(r => setTimeout(r, ms));
    // Open with a few finished commands so the box is never empty, then keep typing from there
    const shown = 3;
    steps.slice(0, shown).forEach(([, cmd, out]) => { line('cmd', cmd); line('out', out); });
    (async function loop() {
        for (let i = shown; ; i++) {
            const [name, cmd, out] = steps[i % steps.length];
            while (!body.offsetParent) await wait(500);
            stage(name);
            const el = line('cmd typing', '');
            const text = el.appendChild(document.createTextNode(''));
            for (const ch of cmd) { text.data += ch; await wait(26); }
            el.classList.remove('typing');
            await wait(380);
            line('out', out);
            while (body.children.length > 16) body.firstChild.remove(); // scrolled out of view
            await wait(1000);
        }
    })();
}

typeTerminal(document.getElementById('term-body'), [
    ['infra', 'terraform apply -auto-approve', 'Apply complete! Resources: 12 added, 0 changed, 0 destroyed.'],
    ['infra', 'docker build -t llm-api:v1 .', 'Successfully tagged llm-api:v1'],
    ['scale', 'kubectl apply -f deploy.yaml', 'deployment.apps/llm-api created'],
    ['scale', 'kubectl autoscale deployment llm-api --min=2 --max=16 --cpu-percent=70', 'horizontalpodautoscaler.autoscaling/llm-api autoscaled'],
    ['train', 'torchrun --nproc_per_node=8 train.py --fsdp', 'step 1200 · loss 1.42 · 4,812 tok/s/GPU'],
    ['train', 'nvidia-smi --query-gpu=name,utilization.gpu --format=csv,noheader', 'NVIDIA H100 80GB HBM3, 97 %'],
    ['serve', 'vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 2', 'INFO: Uvicorn running on http://0.0.0.0:8000'],
    ['serve', 'curl -s localhost:8000/v1/chat/completions -d @ask.json', '200 OK · first token in 84 ms · 112 tok/s']
]);

// About page, set up on first visit: whoami terminal + impact numbers that count up when scrolled into view.
function initAboutFx() {
    const view = document.getElementById('author-view');
    if (view.dataset.about) return;
    view.dataset.about = '1';
    initCardFx(view); // same cursor tilt + glow as the Coding/Projects cards
    typeTerminal(document.getElementById('about-term'), [
        ['whoami', 'whoami', 'joel · AI infra engineer · builds InfraDojo · security focal'],
        ['infra', 'vllm serve llama-3.1-8b --enable-prefix-caching', 'PagedAttention + continuous batching · 2.4x throughput · 35% lower cost'],
        ['infra', 'python finetune.py --method qlora --bits 4', 'up to 18x less GPU memory · trains on a single GPU'],
        ['agents', 'rag query "refund policy" --hybrid --rerank', 'qdrant + faiss · hybrid search · re-ranked top 5'],
        ['agents', 'agent run --tools search,sql --guardrails on', 'deployed on docker + kubernetes · guardrails on every tool call'],
        ['security', 'threat-model --method STRIDE watsonx.governance', 'threats, reviews and risk assessments logged'],
        ['security', 'ci scan --sast --dast --deps --containers', 'compliance: FedRAMP · SOC 2 · HIPAA · FIPS'],
        ['whoami', 'cat now.txt', 'building InfraDojo: free AI infrastructure lessons for everyone']
    ]);
    if (reduceHomeMotion) return; // numbers already show their final values in the HTML
    // Writes a text node's .data, not textContent, so each frame is a cheap characterData change.
    const decimals = (el) => (el.dataset.count.split('.')[1] || '').length;
    const io = new IntersectionObserver(entries => entries.forEach(en => {
        if (!en.isIntersecting) return;
        io.unobserve(en.target);
        const node = en.target.firstChild, to = parseFloat(en.target.dataset.count), dec = decimals(en.target), t0 = performance.now();
        (function tick(now) {
            const k = Math.min(1, (now - t0) / 1200);
            node.data = (to * (1 - Math.pow(1 - k, 3))).toFixed(dec);
            if (k < 1) requestAnimationFrame(tick);
        })(t0);
    }), { threshold: 0.6 });
    view.querySelectorAll('[data-count]').forEach(n => { n.firstChild.data = (0).toFixed(decimals(n)); io.observe(n); });
}

// Navigate from a hand-built view (e.g. Projects cards) into a real content file
function openDoc(path) {
    window.location.hash = toHash(path);
}

// Build a project card's inner HTML from its data object (see mlProjects / sideProjects).
// `delay` staggers the card's entrance animation (seconds).
function projectCardHtml(p, delay = 0, isSideProject = false) {
    const isLive = p.status === 'Live';
    const statusLabel = isSideProject ? `${p.status} experiment` : p.status;
    const ctaLabel = escapeHtml(p.ctaLabel || 'Learn More');
    const roll = `<span class="ct-roll"><span>${ctaLabel}</span><span aria-hidden="true">${ctaLabel}</span></span>`;
    let ctaHtml = '';
    if (p.external && p.link) {
        ctaHtml = `<a href="${p.link}" target="_blank" rel="noopener noreferrer" class="ct-cta">${roll}<span class="material-symbols-outlined">arrow_outward</span></a>`;
    } else if (p.link) {
        const escapedLink = p.link.replace(/'/g, "\\'");
        ctaHtml = `<button onclick="openDoc('${escapedLink}')" class="ct-cta">${roll}<span class="material-symbols-outlined">arrow_forward</span></button>`;
    }

    const journeyHtml = Array.isArray(p.journey) && p.journey.length
        ? `<span class="ct-journey">${p.journey.map(step => `<span><span class="material-symbols-outlined">${step.icon}</span>${escapeHtml(step.label)}</span>`).join('')}</span>`
        : '';

    // Diagrams are white-background PNGs, so the panel stays white in dark mode too.
    const imageHtml = p.image
        ? `<span class="ct-img"><img src="${escapeHtml(encodeURI(p.image))}" alt="${escapeHtml(p.imageAlt || p.title)}" loading="lazy"></span>`
        : '';

    return `
        <div class="ct-card projects-fade-item${p.featured ? ' ct-featured ct-hero-card' : ''}" data-tags="${p.tags.join(',')}" style="animation-delay: ${delay}s;">
            <span class="ct-glow" aria-hidden="true"></span>
            <span class="ct-top">
                <span class="ct-icon material-symbols-outlined">${p.icon}</span>
                <span class="ct-status${isLive ? ' is-live' : ''}">${escapeHtml(statusLabel)}</span>
            </span>
            ${imageHtml}
            <h3>${escapeHtml(p.title)}</h3>
            <p>${escapeHtml(p.description)}</p>
            ${journeyHtml}
            <span class="ct-foot">
                <span class="ct-host">${p.tags.map(t => escapeHtml(PROJECT_TAG_LABELS[t] || t)).join(' · ')}</span>
                ${ctaHtml}
            </span>
        </div>`;
}

// Populate the Projects view's filter bar and card grids from mlProjects / sideProjects
function renderProjectsView() {
    const liveGrid = document.getElementById('projects-live-grid');
    const sideGrid = document.getElementById('projects-side-grid');
    const filterBar = document.getElementById('projects-filter-bar');

    liveGrid.innerHTML = mlProjects.map((p, i) => projectCardHtml(p, 0.2 + i * 0.08)).join('');
    sideGrid.innerHTML = sideProjects.map((p, i) => projectCardHtml(p, 0.2 + i * 0.08, true)).join('');

    const allTags = [...new Set(mlProjects.flatMap(p => p.tags))];
    filterBar.innerHTML = ['all', ...allTags].map(tag => {
        const label = tag === 'all' ? 'All' : (PROJECT_TAG_LABELS[tag] || tag);
        const className = tag === 'all' ? FILTER_TAG_ACTIVE : FILTER_TAG_INACTIVE;
        return `<button data-tag="${tag}" class="${className}">${label}</button>`;
    }).join('');

    setupProjectCardFilters(document.getElementById('projects-view'));
    const all = [...mlProjects, ...sideProjects];
    document.getElementById('projects-count-total').textContent = all.length;
    document.getElementById('projects-count-live').textContent = all.filter(p => p.status === 'Live').length;
    document.getElementById('projects-count-ml').textContent = String(mlProjects.length).padStart(2, '0');
    document.getElementById('projects-count-side').textContent = String(sideProjects.length).padStart(2, '0');
    initCardFx(document.getElementById('projects-view'), 'projects-flap', PROJECTS_FLAP_WORDS);
}

// Display the hand-built ML and GenAI Projects view
function showProjectsView() {
    currentFilePath = '';
    setQuickReviseVisible(false);

    document.getElementById('home-view').style.display = 'none';
    document.getElementById('reader-view').style.display = 'none';
    document.getElementById('search-view').style.display = 'none';
    document.getElementById('error-view').style.display = 'none';
    document.getElementById('author-view').style.display = 'none';
    document.getElementById('projects-view').style.display = 'block';
    hideCardViews();
    document.getElementById('sidebar-tree-container').style.display = 'none';

    document.querySelectorAll('.tree-file').forEach(el => {
        el.className = 'tree-file flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label';
    });

    const catBtns = document.querySelectorAll('.cat-btn');
    catBtns.forEach(btn => {
        if (btn.dataset.category === 'The Build Lab') {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg bg-primary-container text-on-primary-container font-medium transition-all text-left";
        } else {
            btn.className = "cat-btn w-full flex items-center justify-between p-3 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors text-left";
        }
    });
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 text-on-surface-variant hover:bg-surface-container-high rounded-lg transition-colors';

    renderProjectsView();

    document.getElementById('progress-bar').style.width = '0%';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

// Parsing custom alert quote blocks
function parseAlertBlocks(markdown) {
    const alertRegex = /^>\s*\[\!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*\n((?:^>.*\n?)*)/gim;
    return markdown.replace(alertRegex, (match, type, content) => {
        const cleanContent = content.replace(/^>\s?/gm, '').trim();
        const cleanType = type.toLowerCase();

        let iconName = 'info';
        if (cleanType === 'note') iconName = 'info';
        else if (cleanType === 'tip') iconName = 'lightbulb';
        else if (cleanType === 'important') iconName = 'priority_high';
        else if (cleanType === 'warning') iconName = 'warning';
        else if (cleanType === 'caution') iconName = 'report';

        return `<div class="alert-box ${cleanType}">
<div class="alert-title">
<span class="material-symbols-outlined text-sm">${iconName}</span>
<span>${type}</span>
</div>
<div class="alert-body">${marked.parse(cleanContent)}</div>
</div>\n\n`;
    });
}

// Copy buttons code blocks
// Wire up tag-filter bars for project card grids embedded in markdown.
// A filter bar is a container with [data-filter-group="<selector of the card grid>"],
// holding buttons with [data-tag="..."]. Cards inside the grid carry [data-tags="a,b,c"].
// Clicking a tag button shows only cards whose data-tags include it ("all" resets).
const FILTER_TAG_ACTIVE = 'filter-tag inline-flex items-center px-3 py-1.5 rounded-full text-xs font-label font-semibold border border-primary bg-primary text-on-primary transition-colors cursor-pointer';
const FILTER_TAG_INACTIVE = 'filter-tag inline-flex items-center px-3 py-1.5 rounded-full text-xs font-label font-semibold border border-outline-variant text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer';

function setupProjectCardFilters(scope) {
    scope.querySelectorAll('[data-filter-group]').forEach(group => {
        const cardsContainer = scope.querySelector(group.dataset.filterGroup);
        if (!cardsContainer) return;

        const cards = cardsContainer.querySelectorAll('[data-tags]');
        const buttons = group.querySelectorAll('[data-tag]');

        buttons.forEach(btn => {
            btn.addEventListener('click', () => {
                buttons.forEach(b => b.className = FILTER_TAG_INACTIVE);
                btn.className = FILTER_TAG_ACTIVE;

                const tag = btn.dataset.tag;
                cards.forEach(card => {
                    const tags = (card.dataset.tags || '').split(',').map(t => t.trim());
                    const show = tag === 'all' || tags.includes(tag);
                    card.classList.toggle('project-card-hidden', !show);
                });
            });
        });
    });
}

function addCopyButtons() {
    const preBlocks = document.querySelectorAll('.markdown-body pre');
    preBlocks.forEach(pre => {
        if (pre.parentNode.classList.contains('code-wrapper')) return;

        const wrapper = document.createElement('div');
        wrapper.className = 'code-wrapper';

        pre.parentNode.insertBefore(wrapper, pre);
        wrapper.appendChild(pre);

        const button = document.createElement('button');
        button.className = 'copy-code-btn';
        button.innerText = 'Copy';
        button.addEventListener('click', () => {
            const code = pre.querySelector('code');
            navigator.clipboard.writeText(code.innerText).then(() => {
                button.innerText = 'Copied!';
                setTimeout(() => { button.innerText = 'Copy'; }, 2000);
            });
        });
        wrapper.appendChild(button);
    });
}

// ── Zoom Lightbox & Magnifier for Images & Mermaid Diagrams ──
// initZoomLightbox() is called after every lesson navigation, but everything here is
// event-delegated from `document`, so it only needs to be wired up ONCE for the whole
// session. Delegation matters for two reasons:
//   1. It works for whatever is on screen right now — including Mermaid diagrams that
//      finish rendering late or get re-rendered in place (theme toggle) — with no
//      per-element listeners to lose, duplicate, or leave dangling.
//   2. The lens is fully stateless: every mouse move (and every scroll) re-checks what is
//      under the pointer and shows or hides the lens accordingly, so it cannot get stuck
//      on screen after the hovered element moves, changes, or disappears.
let zoomLightboxGlobalInitialized = false;
let zoomHideLens = () => {};

function initZoomLightbox() {
    // Repeat calls (one per navigation) just make sure no lens survives the page swap.
    zoomHideLens();
    if (zoomLightboxGlobalInitialized) return;
    zoomLightboxGlobalInitialized = true;

    const lightbox = document.getElementById('zoom-lightbox');
    const contentWrap = document.getElementById('zoom-lightbox-content');
    const zoomLevel = document.getElementById('zoom-level');
    const magLens = document.getElementById('mag-lens');
    const markdownRoot = document.getElementById('markdown-content');
    const MAG_SCALE = 2.5;
    const LENS_SIZE = 180;
    const LENS_BORDER = 3; // keep in sync with .mag-lens border in styles.css
    let scale = 1, translateX = 0, translateY = 0;
    let isDragging = false, startX = 0, startY = 0;

    // ── Lightbox ──
    function applyTransform() {
        contentWrap.style.transform = `translate(${translateX}px, ${translateY}px) scale(${scale})`;
        zoomLevel.textContent = Math.round(scale * 100) + '%';
    }
    function openLightbox(el) {
        contentWrap.innerHTML = '';
        let clone;
        if (el.tagName === 'IMG') {
            clone = document.createElement('img');
            clone.src = el.src;
            clone.alt = el.alt || '';
        } else {
            clone = el.cloneNode(true);
        }
        contentWrap.appendChild(clone);
        scale = 1; translateX = 0; translateY = 0;
        applyTransform();
        lightbox.classList.add('active');
        document.body.style.overflow = 'hidden';
    }
    function closeLightbox() {
        lightbox.classList.remove('active');
        document.body.style.overflow = '';
    }

    // ── Magnifier ──
    // The zoomable thing under a given event target: an <img>, or the outermost <svg> of a
    // Mermaid diagram (not a nested icon <svg> inside it).
    function zoomableAt(target) {
        if (!target || !target.closest) return null;
        const img = target.closest('#markdown-content img');
        if (img) return img;
        const diagram = target.closest('#markdown-content .mermaid');
        return diagram ? diagram.querySelector('svg') : null;
    }

    function getImageURL(el) {
        if (el.tagName === 'IMG') return el.currentSrc || el.src;
        // Mermaid SVG: serialize to a data URL the lens can use as a background image
        const clone = el.cloneNode(true);
        clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');

        // Inject current theme's text color into the SVG so it is preserved in the data URL image
        const computedColor = getComputedStyle(document.documentElement).getPropertyValue('--color-on-background').trim();
        if (computedColor) {
            const svgStyle = document.createElementNS('http://www.w3.org/2000/svg', 'style');
            svgStyle.textContent = `.messageText, .labelText, .loopText { fill: ${computedColor} !important; }`;
            clone.appendChild(svgStyle);
        }

        const svgStr = new XMLSerializer().serializeToString(clone);
        return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svgStr);
    }

    let hoverEl = null;      // element the lens is currently magnifying
    let lensURL = null;      // its image URL (recomputed only when the hovered element changes)
    let appliedURL = null;   // URL currently set as the lens background
    let lastX = 0, lastY = 0;

    function hideLens() {
        magLens.classList.remove('active');
        document.body.classList.remove('mag-on');
        hoverEl = null;
        lensURL = null;
    }
    zoomHideLens = hideLens;

    // Show/move/hide the lens for a pointer at (x, y) whose event target is `target`.
    function syncLens(x, y, target) {
        const el = zoomableAt(target);
        if (!el) { hideLens(); return; }

        if (el !== hoverEl) {
            hoverEl = el;
            lensURL = getImageURL(el);
        }
        if (!lensURL) { hideLens(); return; }

        const rect = el.getBoundingClientRect();
        if (!rect.width || !rect.height) { hideLens(); return; }

        if (appliedURL !== lensURL) {
            magLens.style.backgroundImage = `url("${lensURL}")`;
            appliedURL = lensURL;
        }
        magLens.style.backgroundSize = `${rect.width * MAG_SCALE}px ${rect.height * MAG_SCALE}px`;

        // Offset of the background so the point under the cursor sits at the lens center.
        // These offsets are routinely NEGATIVE (cursor within ~36px of the top/left edge —
        // which is most of the area of a small diagram), so they must be interpolated as
        // signed numbers. Writing `-${bgX}px` produced the invalid value `--45px`, which the
        // browser silently rejects, freezing the lens content in place.
        const centerOffset = (LENS_SIZE - LENS_BORDER * 2) / 2;
        const bgX = (x - rect.left) * MAG_SCALE - centerOffset;
        const bgY = (y - rect.top) * MAG_SCALE - centerOffset;
        magLens.style.backgroundPosition = `${-bgX}px ${-bgY}px`;

        magLens.style.left = `${x - LENS_SIZE / 2}px`;
        magLens.style.top = `${y - LENS_SIZE / 2}px`;
        magLens.classList.add('active');
        document.body.classList.add('mag-on');
    }

    document.addEventListener('mousemove', (e) => {
        lastX = e.clientX; lastY = e.clientY;
        syncLens(e.clientX, e.clientY, e.target);
    }, { passive: true });

    // Scrolling moves content under a stationary cursor without firing mousemove, which
    // used to strand the lens over the wrong spot. Re-check what is under the pointer.
    // (capture = true so scrolls of inner scroll containers are caught too)
    document.addEventListener('scroll', () => {
        if (!hoverEl) return;
        syncLens(lastX, lastY, document.elementFromPoint(lastX, lastY));
    }, { passive: true, capture: true });

    // Pointer left the browser window / window lost focus: no more mousemoves will arrive.
    document.addEventListener('mouseout', (e) => { if (!e.relatedTarget) hideLens(); });
    window.addEventListener('blur', hideLens);

    // Click on an image/diagram opens the full lightbox. Capture phase on the content root
    // so it runs before (and stops) the SPA link-interceptor, same as the old per-element
    // click handler that called stopPropagation().
    markdownRoot.addEventListener('click', (e) => {
        const el = zoomableAt(e.target);
        if (!el) return;
        e.stopPropagation();
        hideLens();
        openLightbox(el);
    }, true);

    // ── Lightbox chrome ──
    document.getElementById('zoom-close').addEventListener('click', closeLightbox);
    lightbox.addEventListener('click', (e) => { if (e.target === lightbox) closeLightbox(); });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeLightbox(); });

    // Zoom buttons
    document.getElementById('zoom-in-btn').addEventListener('click', (e) => {
        e.stopPropagation(); scale = Math.min(scale * 1.3, 8); applyTransform();
    });
    document.getElementById('zoom-out-btn').addEventListener('click', (e) => {
        e.stopPropagation(); scale = Math.max(scale / 1.3, 0.2); applyTransform();
    });
    document.getElementById('zoom-reset-btn').addEventListener('click', (e) => {
        e.stopPropagation(); scale = 1; translateX = 0; translateY = 0; applyTransform();
    });

    // Mouse wheel zoom
    lightbox.addEventListener('wheel', (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? 0.9 : 1.1;
        scale = Math.min(Math.max(scale * delta, 0.2), 8);
        applyTransform();
    }, { passive: false });

    // Drag to pan
    lightbox.addEventListener('mousedown', (e) => {
        if (e.target.closest('.zoom-toolbar') || e.target.closest('.zoom-close-btn')) return;
        isDragging = true; startX = e.clientX - translateX; startY = e.clientY - translateY;
        lightbox.classList.add('dragging');
    });
    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        translateX = e.clientX - startX; translateY = e.clientY - startY;
        applyTransform();
    });
    window.addEventListener('mouseup', () => {
        isDragging = false; lightbox.classList.remove('dragging');
    });
}

// Local image path resolution
function fixRelativeImages() {
    const images = document.querySelectorAll('#markdown-content img');
    images.forEach(img => {
        const src = img.getAttribute('src');
        if (!src) return;

        if (src.startsWith('http://') || src.startsWith('https://') || src.startsWith('data:')) {
            return;
        }

        const resolvedSrc = resolveRelativePath(currentFilePath, src);
        img.setAttribute('src', resolvedSrc);
    });
}

// Highlight active sidebar file path & expand its folders recursively
function highlightActiveFileInSidebar(filePath) {
    document.querySelectorAll('.tree-file').forEach(el => {
        if (el.dataset.filepath === filePath) {
            el.className = "tree-file active flex items-start gap-2 p-2 rounded-lg bg-primary-container text-on-primary-container font-medium transition-all cursor-pointer text-sm font-label";

            let parent = el.closest('.tree-children');
            while (parent) {
                parent.classList.remove('hidden');
                const parentNode = parent.closest('.tree-node');
                if (parentNode) {
                    const chevron = parentNode.querySelector('.tree-folder-chevron');
                    if (chevron) chevron.classList.add('rotate-90');
                }
                parent = parentNode ? parentNode.parentElement.closest('.tree-children') : null;
            }

            const phaseContainer = el.closest('.phase-container');
            if (phaseContainer && phaseContainer.classList.contains('hidden')) {
                document.querySelectorAll('.phase-container').forEach(pc => {
                    pc.classList.add('hidden');
                    const header = pc.previousElementSibling;
                    if (header) {
                        const chevron = header.querySelector('.phase-chevron');
                        if (chevron) chevron.innerText = 'chevron_right';
                    }
                });

                phaseContainer.classList.remove('hidden');
                const header = phaseContainer.previousElementSibling;
                if (header) {
                    const chevron = header.querySelector('.phase-chevron');
                    if (chevron) chevron.innerText = 'expand_more';
                }
            }
        } else {
            el.className = "tree-file flex items-start gap-2 p-2 rounded-lg text-on-surface-variant hover:bg-surface-container-high transition-colors cursor-pointer text-sm font-label";
        }
    });
}

// Load Markdown file and update UI view panels
// ── Interactive Interview Practice ──
// Turns "## Interview Practice" (bold-numbered question + <details> answer) into accordion
// cards: write your own answer, reveal the model answer, self-rate, and track progress.
function makeInterviewInteractive() {
    const container = document.getElementById('markdown-content');
    if (!container) return;
    const h2 = Array.from(container.querySelectorAll('h2')).find(h => /interview practice/i.test(h.textContent));
    if (!h2) return;

    const items = [];
    const originals = [];
    for (let el = h2.nextElementSibling; el && el.tagName !== 'H2'; el = el.nextElementSibling) {
        const num = el.tagName === 'P' ? el.firstElementChild : null;
        if (num && num.tagName === 'STRONG' && /^\d+\.$/.test(num.textContent.trim())) {
            num.remove();
            items.push({ q: el, a: null });
            originals.push(el);
        } else if (el.tagName === 'DETAILS' && items.length && !items[items.length - 1].a) {
            items[items.length - 1].a = el;
            originals.push(el);
        }
    }
    if (items.length === 0) return;

    const storageKey = `interview_${currentFilePath}`;
    let state = {};
    try { state = JSON.parse(localStorage.getItem(storageKey)) || {}; } catch (e) { state = {}; }
    const save = () => { try { localStorage.setItem(storageKey, JSON.stringify(state)); } catch (e) { /* storage blocked: progress just won't persist */ } };

    const RATINGS = [['nailed', 'Nailed it'], ['partly', 'Partly'], ['missed', 'Missed it']];
    const root = document.createElement('div');
    root.className = 'ip';
    root.innerHTML = `
        <div class="ip-bar">
            <div class="ip-progress"><span></span></div>
            <span class="ip-count"></span>
            <button type="button" class="ip-link" data-act="toggle-all">Expand all</button>
            <button type="button" class="ip-link" data-act="reset">Reset</button>
        </div>`;

    items.forEach((item, i) => {
        const s = state[i] || {};
        const card = document.createElement('div');
        card.className = 'ip-card';
        card.innerHTML = `
            <button type="button" class="ip-head" aria-expanded="false">
                <span class="ip-num">${i + 1}</span>
                <span class="ip-q"></span>
                <span class="ip-plus" aria-hidden="true"></span>
            </button>
            <div class="ip-body"><div class="ip-body-inner">
                <label class="ip-label">Try it first: write your answer (saved in this browser)</label>
                <textarea class="ip-text" rows="4" placeholder="Outline your answer here before peeking..."></textarea>
                <button type="button" class="ip-reveal">Reveal model answer</button>
                <div class="ip-answer" hidden>
                    <div class="ip-answer-body"></div>
                    <div class="ip-rate"><span>How did you do?</span>${RATINGS.map(([k, label]) => `<button type="button" class="ip-rate-btn" data-rate="${k}">${label}</button>`).join('')}</div>
                </div>
            </div></div>`;
        const qSpan = card.querySelector('.ip-q');
        while (item.q.firstChild) qSpan.appendChild(item.q.firstChild);
        qSpan.innerHTML = qSpan.innerHTML.trimStart();
        const body = card.querySelector('.ip-answer-body');
        if (item.a) {
            Array.from(item.a.childNodes).forEach(n => { if (n.nodeName !== 'SUMMARY') body.appendChild(n); });
        } else {
            card.querySelector('.ip-reveal').remove();
        }

        const text = card.querySelector('.ip-text');
        text.value = s.text || '';
        text.addEventListener('input', () => { (state[i] = state[i] || {}).text = text.value; save(); });

        const answer = card.querySelector('.ip-answer');
        const reveal = card.querySelector('.ip-reveal');
        const showAnswer = () => { answer.hidden = false; if (reveal) reveal.hidden = true; };
        if (reveal) reveal.addEventListener('click', () => { showAnswer(); (state[i] = state[i] || {}).revealed = true; save(); });
        if (s.revealed || s.rating) showAnswer();

        const head = card.querySelector('.ip-head');
        head.addEventListener('click', () => {
            const open = !card.classList.contains('open');
            card.classList.toggle('open', open);
            head.setAttribute('aria-expanded', String(open));
            syncToggleAll();
        });

        const applyRating = () => {
            const r = (state[i] || {}).rating;
            card.dataset.rating = r || '';
            card.querySelectorAll('.ip-rate-btn').forEach(b => b.classList.toggle('active', b.dataset.rate === r));
        };
        card.querySelectorAll('.ip-rate-btn').forEach(b => b.addEventListener('click', () => {
            (state[i] = state[i] || {}).rating = b.dataset.rate;
            save(); applyRating(); updateProgress();
        }));
        applyRating();
        root.appendChild(card);
    });

    const cards = () => Array.from(root.querySelectorAll('.ip-card'));
    const toggleAllBtn = root.querySelector('[data-act="toggle-all"]');
    function syncToggleAll() { toggleAllBtn.textContent = cards().every(c => c.classList.contains('open')) ? 'Collapse all' : 'Expand all'; }
    function updateProgress() {
        const done = Object.values(state).filter(v => v && v.rating).length;
        root.querySelector('.ip-progress span').style.width = `${(done / items.length) * 100}%`;
        root.querySelector('.ip-count').textContent = `${done} / ${items.length} practiced`;
    }
    toggleAllBtn.addEventListener('click', () => {
        const open = !cards().every(c => c.classList.contains('open'));
        cards().forEach(c => { c.classList.toggle('open', open); c.querySelector('.ip-head').setAttribute('aria-expanded', String(open)); });
        syncToggleAll();
    });
    root.querySelector('[data-act="reset"]').addEventListener('click', () => {
        if (!confirm('Clear your answers and ratings for this lesson?')) return;
        state = {}; save();
        cards().forEach(c => {
            c.querySelector('.ip-text').value = '';
            const ans = c.querySelector('.ip-answer'); ans.hidden = true;
            const rv = c.querySelector('.ip-reveal'); if (rv) rv.hidden = false;
            c.dataset.rating = '';
            c.querySelectorAll('.ip-rate-btn').forEach(b => b.classList.remove('active'));
        });
        updateProgress();
    });

    h2.after(root);
    originals.forEach(el => el.remove());
    updateProgress();
}

// Order in which a question's options are shown: a fixed shuffle seeded by the question, so the right answer
// isn't always B and the order stays put between visits. "All of the above" stays last.
function quizOptionOrder(texts, seed) {
    const last = i => /^(all|none|both|neither)\b.*\b(above|these|them)\b/i.test(texts[i].replace(/^[A-Z][)\].]\s*/i, ''));
    const all = texts.map((_, i) => i), order = all.filter(i => !last(i));
    let h = [...seed].reduce((a, c) => Math.imul(a ^ c.charCodeAt(0), 16777619) >>> 0, 2166136261);
    const next = () => { h = (h + 0x6D2B79F5) >>> 0; let t = Math.imul(h ^ (h >>> 15), 1 | h); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    return [...order, ...all.filter(last)];
}

// ── Interactive Quiz Engine ──
// Detects quiz patterns in rendered markdown and makes them clickable with radio buttons
function makeQuizInteractive() {
    const container = document.getElementById('markdown-content');
    if (!container) return;

    // Find all h3 headings that look like quiz questions
    const questionHeadings = Array.from(container.querySelectorAll('h3')).filter(h3 => {
        return /question\s+\d+/i.test(h3.textContent);
    });

    if (questionHeadings.length === 0) return;

    // ── Parse quiz metadata from the page content ──
    const fullText = container.textContent;
    // Only questions with options can be clicked, so written (short answer) questions don't count towards the score
    const hasOptions = h3 => {
        for (let el = h3.nextElementSibling; el && !/^(H2|H3|HR)$/.test(el.tagName); el = el.nextElementSibling) {
            if (/^[-*+\s]*(\[[\s*xX]?\]\s*)?[A-Z][)\].]/.test(el.textContent.trim())) return true;
        }
        return false;
    };
    const totalQuestions = questionHeadings.filter(hasOptions).length;
    if (totalQuestions === 0) return;

    // Try to parse passing score: "Passing Score: 70% (20/28 correct)" or "80% (40/50 correct)"
    let passingPercent = 70; // default
    const passingMatch = fullText.match(/Passing\s+Score:?\s*(\d+)%/i);
    if (passingMatch) passingPercent = parseInt(passingMatch[1]);

    const passingCount = Math.ceil((passingPercent / 100) * totalQuestions);

    // ── Quiz state ──
    let quizState = {
        correct: 0,
        wrong: 0,
        total: totalQuestions,
        answered: 0,
        questionStates: {} // track per-question state for retry
    };

    // ── Load saved quiz state if any ──
    const storageKey = `quiz_answers_${currentFilePath}`;
    let savedAnswers = {};
    try {
        const saved = localStorage.getItem(storageKey);
        if (saved) {
            savedAnswers = JSON.parse(saved);
        }
    } catch (e) {
        console.error('Failed to load quiz progress', e);
    }

    // ── Build scoreboard ──
    const scoreboard = document.createElement('div');
    scoreboard.className = 'quiz-scoreboard';
    scoreboard.id = 'quiz-scoreboard';
    scoreboard.innerHTML = `
                <div class="quiz-scoreboard-left">
                    <div class="quiz-score-pct" id="quiz-score-pct">0%</div>
                    <div class="quiz-score-info">
                        <div class="quiz-score-title" id="quiz-score-title">Quiz in Progress</div>
                        <div class="quiz-score-subtitle">Pass: ${passingPercent}% (${passingCount}/${totalQuestions})</div>
                    </div>
                </div>
                <div class="quiz-scoreboard-right">
                    <div class="quiz-score-pills">
                        <span class="quiz-pill quiz-pill-correct">
                            <span class="material-symbols-outlined" style="font-size:16px">check_circle</span>
                            <span id="quiz-sb-correct">0</span>
                        </span>
                        <span class="quiz-pill quiz-pill-wrong">
                            <span class="material-symbols-outlined" style="font-size:16px">cancel</span>
                            <span id="quiz-sb-wrong">0</span>
                        </span>
                        <span class="quiz-pill quiz-pill-remaining">
                            <span class="material-symbols-outlined" style="font-size:16px">radio_button_unchecked</span>
                            <span id="quiz-sb-remaining">${totalQuestions}</span>
                        </span>
                    </div>
                    <button class="quiz-reset-all-btn" id="quiz-reset-all-btn">
                        <span class="material-symbols-outlined" style="font-size:16px">restart_alt</span>
                        Reset All
                    </button>
                </div>
            `;

    // Append scoreboard to the end of the container to enable sticky bottom behavior
    container.appendChild(scoreboard);

    // ── Scoreboard update function ──
    function updateScoreboard() {
        const pct = quizState.total > 0 ? Math.round((quizState.correct / quizState.total) * 100) : 0;

        // Update percentage display
        const pctEl = document.getElementById('quiz-score-pct');
        pctEl.textContent = `${pct}%`;

        // Color the percentage based on status
        if (quizState.answered === 0) {
            pctEl.className = 'quiz-score-pct';
        } else if (quizState.correct >= passingCount) {
            pctEl.className = 'quiz-score-pct quiz-score-pct-passed';
        } else if (quizState.answered === quizState.total && quizState.correct < passingCount) {
            pctEl.className = 'quiz-score-pct quiz-score-pct-failed';
        } else {
            pctEl.className = 'quiz-score-pct';
        }

        // Update pills
        document.getElementById('quiz-sb-correct').textContent = quizState.correct;
        document.getElementById('quiz-sb-wrong').textContent = quizState.wrong;
        document.getElementById('quiz-sb-remaining').textContent = quizState.total - quizState.answered;

        // Update title and pass/fail status
        const titleEl = document.getElementById('quiz-score-title');
        if (quizState.answered === quizState.total) {
            if (quizState.correct >= passingCount) {
                titleEl.innerHTML = `<span class="quiz-status-badge quiz-status-passed">
                            <span class="material-symbols-outlined" style="font-size:16px">emoji_events</span> Passed!
                        </span> ${quizState.correct}/${quizState.total} correct`;
            } else {
                titleEl.innerHTML = `<span class="quiz-status-badge quiz-status-failed">
                            <span class="material-symbols-outlined" style="font-size:16px">close</span> Not Passed
                        </span> ${quizState.correct}/${quizState.total} correct`;
            }
        } else if (quizState.answered > 0) {
            titleEl.textContent = `${quizState.correct}/${quizState.answered} correct so far`;
        } else {
            titleEl.textContent = 'Quiz in Progress';
        }

        if (quizState.answered === quizState.total) {
            recordQuizResult(currentFilePath, quizState.correct >= passingCount);
        }
    }

    // ── Process each question ──
    const allRetryBtns = [];
    const allQuestionOptionSets = [];

    questionHeadings.forEach((h3, qIndex) => {
        const questionElements = [];
        let sibling = h3.nextElementSibling;
        while (sibling) {
            if (sibling.tagName === 'H3' || sibling.tagName === 'H2' || sibling.tagName === 'HR') break;
            questionElements.push(sibling);
            sibling = sibling.nextElementSibling;
        }

        if (questionElements.length === 0) return;

        let correctAnswer = '';
        let correctAnswers = [];
        let answerEl = null;
        let explanationEls = [];
        let questionTextEls = [];
        let rawOptionLines = [];
        let optionSourceEls = [];
        let foundAnswer = false;

        for (const elem of questionElements) {
            const text = elem.textContent.trim();

            if (/^(Correct\s+)?Answers?:?\s*[A-Z]/i.test(text)) {
                answerEl = elem;
                const match = text.match(/(?:Correct\s+)?Answers?:?\s*([A-Z](?:\s*,\s*[A-Z])*)/i);
                if (match) {
                    correctAnswer = match[1].toUpperCase().replace(/\s+/g, '');
                    correctAnswers = correctAnswer.split(',').map(l => l.trim());
                }
                foundAnswer = true;
                // "**Explanation**: …" on the next line of the same paragraph
                const rest = elem.innerHTML.split(/<br\s*\/?>|\n/i).slice(1).join(' ').trim();
                if (rest) {
                    const p = document.createElement('p');
                    p.innerHTML = rest;
                    explanationEls.push(p);
                }
                continue;
            }

            if (foundAnswer) {
                explanationEls.push(elem);
                continue;
            }

            const innerHtml = elem.innerHTML || '';
            const htmlLines = innerHtml.split(/<br\s*\/?>/i).map(l => l.trim()).filter(l => l);
            let hasOptions = false;

            for (const line of htmlLines) {
                const temp = document.createElement('span');
                temp.innerHTML = line;
                const lineText = temp.textContent.trim();
                const cleanLineText = lineText.replace(/^[-*+\s]*\[[\s*xX]?\]\s*/, '').trim();

                if (/^[A-Z][)\].]/i.test(cleanLineText)) {
                    hasOptions = true;
                    rawOptionLines.push({ text: cleanLineText, html: line.replace(/^[-*+\s]*\[[\s*xX]?\]\s*/, '').trim() });
                }
            }

            if (hasOptions) {
                optionSourceEls.push(elem);
            } else if (rawOptionLines.length === 0) {
                questionTextEls.push(elem);
            }
        }

        if (rawOptionLines.length === 0 || correctAnswers.length === 0) return;

        // Build interactive options
        const optionsContainer = document.createElement('div');
        optionsContainer.className = 'quiz-options-container';
        if (correctAnswers.length > 1) {
            optionsContainer.classList.add('multi-select');
        }

        // Shown letters follow the shuffled order; data-letter keeps the file's own letter, which grading and saved answers use
        const shownLetter = {};
        quizOptionOrder(rawOptionLines.map(l => l.text), h3.textContent + rawOptionLines.map(l => l.text).join()).map(i => rawOptionLines[i]).forEach(({ text, html }) => {
            const letterMatch = text.match(/^([A-Z])[)\].]\s*(.*)/is);
            if (!letterMatch) return;

            const letter = letterMatch[1].toUpperCase();
            const htmlMatch = html.match(/^[A-Z][)\].]\s*(.*)/is);
            const optionContent = htmlMatch ? htmlMatch[1].trim() : letterMatch[2].trim();
            const isCorrect = correctAnswers.includes(letter);
            shownLetter[letter] = 'ABCDEFGH'[Object.keys(shownLetter).length];

            const optionDiv = document.createElement('div');
            optionDiv.className = 'quiz-option';
            optionDiv.dataset.letter = letter;
            optionDiv.dataset.correct = isCorrect.toString();

            const selectorClass = correctAnswers.length > 1 ? 'quiz-option-radio checkbox' : 'quiz-option-radio';
            optionDiv.innerHTML = `
                        <span class="${selectorClass}"></span>
                        <span class="quiz-option-letter">${shownLetter[letter]}</span>
                        <span class="quiz-option-text">${optionContent}</span>
                        <span class="quiz-option-result-icon">
                            <span class="material-symbols-outlined" style="font-size:18px">${isCorrect ? 'check' : 'close'}</span>
                        </span>
                    `;

            optionsContainer.appendChild(optionDiv);
        });

        optionSourceEls.forEach(el => { el.style.display = 'none'; });

        // Explanation wrapper
        const explanationWrapper = document.createElement('div');
        explanationWrapper.className = 'quiz-explanation';
        const explanationInner = document.createElement('div');
        explanationInner.className = 'quiz-explanation-inner';

        let explanationHTML = '';
        if (answerEl) {
            if (correctAnswers.length > 1) {
                explanationHTML += `<strong>✓ Correct Answers: ${correctAnswers.map(l => shownLetter[l]).sort().join(', ')}</strong><br>`;
            } else {
                explanationHTML += `<strong>✓ Correct Answer: ${shownLetter[correctAnswers[0]]}</strong><br>`;
            }
        }
        explanationEls.forEach(el => {
            explanationHTML += el.innerHTML.replace(/^(\s*(?:<(?:p|strong|b)>)?\s*)[A-F]\)\s*/, '$1'); // "B) text" repeats the file's letter
            el.style.display = 'none';
        });
        explanationInner.innerHTML = explanationHTML;
        explanationWrapper.appendChild(explanationInner);

        if (answerEl) answerEl.style.display = 'none';

        // Retry button
        const retryBtn = document.createElement('button');
        retryBtn.className = 'quiz-retry-btn';
        retryBtn.innerHTML = `<span class="material-symbols-outlined" style="font-size:15px">refresh</span> Try Again`;
        retryBtn.style.display = 'none';
        allRetryBtns.push(retryBtn);

        // Insert elements
        const lastQuestionTextEl = questionTextEls.length > 0 ? questionTextEls[questionTextEls.length - 1] : h3;
        lastQuestionTextEl.after(optionsContainer);
        optionsContainer.after(explanationWrapper);
        explanationWrapper.after(retryBtn);

        // Click handler
        const allOptions = optionsContainer.querySelectorAll('.quiz-option');
        allQuestionOptionSets.push({ allOptions, explanationWrapper, retryBtn, qIndex });

        function gradeQuestion(save = true) {
            // If this question was previously answered (via retry), undo the previous answer
            if (quizState.questionStates[qIndex]) {
                const prev = quizState.questionStates[qIndex];
                if (prev === 'correct') quizState.correct--;
                else quizState.wrong--;
                quizState.answered--;
            }

            const selectedOpts = Array.from(optionsContainer.querySelectorAll('.quiz-option-selected'));
            const selectedLetters = selectedOpts.map(o => o.dataset.letter);

            let isFullyCorrect = false;
            if (correctAnswers.length > 1) {
                isFullyCorrect = correctAnswers.length === selectedLetters.length &&
                    correctAnswers.every(l => selectedLetters.includes(l));
            } else {
                isFullyCorrect = selectedLetters.length === 1 && selectedLetters[0] === correctAnswers[0];
            }

            allOptions.forEach(o => {
                o.classList.add('quiz-option-disabled');
                const isOptCorrect = o.dataset.correct === 'true';
                const isOptSelected = o.classList.contains('quiz-option-selected');

                if (isOptSelected) {
                    if (isOptCorrect) {
                        o.classList.add('quiz-option-correct');
                    } else {
                        o.classList.add('quiz-option-wrong');
                    }
                } else if (isOptCorrect) {
                    o.classList.add('quiz-option-correct');
                }
            });

            if (isFullyCorrect) {
                quizState.correct++;
                quizState.questionStates[qIndex] = 'correct';
            } else {
                quizState.wrong++;
                quizState.questionStates[qIndex] = 'wrong';
            }

            quizState.answered++;
            updateScoreboard();

            explanationWrapper.classList.add('quiz-explanation-visible');
            retryBtn.style.display = 'inline-flex';

            if (save) {
                savedAnswers[qIndex] = correctAnswers.length > 1 ? selectedLetters.join(',') : selectedLetters[0];
                try {
                    localStorage.setItem(storageKey, JSON.stringify(savedAnswers));
                } catch (e) {
                    console.error('Failed to save quiz progress', e);
                }
            }
        }

        allOptions.forEach(opt => {
            opt.addEventListener('click', () => {
                if (opt.classList.contains('quiz-option-disabled')) return;

                if (correctAnswers.length > 1) {
                    opt.classList.toggle('quiz-option-selected');
                    const selected = optionsContainer.querySelectorAll('.quiz-option-selected');
                    if (selected.length === correctAnswers.length) {
                        gradeQuestion(true);
                    }
                } else {
                    opt.classList.add('quiz-option-selected');
                    gradeQuestion(true);
                }
            });
        });

        // Retry handler
        retryBtn.addEventListener('click', () => {
            // Undo this question's score
            if (quizState.questionStates[qIndex]) {
                const prev = quizState.questionStates[qIndex];
                if (prev === 'correct') quizState.correct--;
                else quizState.wrong--;
                quizState.answered--;
                delete quizState.questionStates[qIndex];
                updateScoreboard();
            }

            allOptions.forEach(o => {
                o.classList.remove('quiz-option-disabled', 'quiz-option-correct', 'quiz-option-wrong', 'quiz-option-selected');
            });
            explanationWrapper.classList.remove('quiz-explanation-visible');
            retryBtn.style.display = 'none';

            // Remove from saved answers and save to localStorage
            delete savedAnswers[qIndex];
            try {
                localStorage.setItem(storageKey, JSON.stringify(savedAnswers));
            } catch (e) {
                console.error('Failed to save quiz progress after retry', e);
            }
        });

        // Restore saved option if any
        if (savedAnswers[qIndex] !== undefined) {
            const savedVal = savedAnswers[qIndex];
            if (correctAnswers.length > 1) {
                const savedLetters = savedVal.split(',');
                allOptions.forEach(o => {
                    if (savedLetters.includes(o.dataset.letter)) {
                        o.classList.add('quiz-option-selected');
                    }
                });
                gradeQuestion(false);
            } else {
                const savedOpt = Array.from(allOptions).find(o => o.dataset.letter === savedVal);
                if (savedOpt) {
                    savedOpt.classList.add('quiz-option-selected');
                    gradeQuestion(false);
                }
            }
        }
    });

    // ── Reset All button handler ──
    document.getElementById('quiz-reset-all-btn').addEventListener('click', () => {
        quizState = {
            correct: 0,
            wrong: 0,
            total: totalQuestions,
            answered: 0,
            questionStates: {}
        };

        allQuestionOptionSets.forEach(({ allOptions, explanationWrapper, retryBtn, submitBtn }) => {
            allOptions.forEach(o => {
                o.classList.remove('quiz-option-disabled', 'quiz-option-correct', 'quiz-option-wrong', 'quiz-option-selected');
            });
            explanationWrapper.classList.remove('quiz-explanation-visible');
            retryBtn.style.display = 'none';
            if (submitBtn) {
                submitBtn.style.display = 'inline-flex';
                submitBtn.disabled = true;
            }
        });

        // Reset savedAnswers and clear localStorage
        savedAnswers = {};
        try {
            localStorage.removeItem(storageKey);
        } catch (e) {
            console.error('Failed to remove quiz progress from localStorage', e);
        }

        updateScoreboard();
        scoreboard.scrollIntoView({ behavior: 'smooth' });
    });

    // Initial render
    updateScoreboard();
}



function getLanguageFromExtension(filePath) {
    const lower = filePath.toLowerCase();
    if (lower.endsWith('dockerfile')) return 'docker';

    const ext = filePath.substring(filePath.lastIndexOf('.')).toLowerCase();
    switch (ext) {
        case '.py': return 'python';
        case '.js': return 'javascript';
        case '.json': return 'json';
        case '.yaml':
        case '.yml': return 'yaml';
        case '.sh': return 'bash';
        case '.toml': return 'toml';
        case '.ini':
        case '.cfg': return 'ini';
        case '.env':
        case '.example': return 'properties';
        case '.md': return 'markdown';
        case '.txt': return 'text';
        default: return 'text';
    }
}

function getIconForFile(filePath) {
    const lower = filePath.toLowerCase();
    if (lower.endsWith('dockerfile')) return 'deployed_code';

    const ext = filePath.substring(filePath.lastIndexOf('.')).toLowerCase();
    switch (ext) {
        case '.py': return 'terminal';
        case '.js': return 'code';
        case '.json': return 'data_object';
        case '.yaml':
        case '.yml': return 'schema';
        case '.sh': return 'terminal';
        case '.toml': return 'tune';
        case '.ini':
        case '.cfg': return 'settings';
        case '.env':
        case '.example': return 'key';
        case '.md': return 'description';
        default: return 'description';
    }
}

function escapeHtml(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

async function loadFile(filePath) {

    currentFilePath = filePath;
    setQuickReviseVisible(!isBuildPath(filePath));

    document.getElementById('home-view').style.display = 'none';
    document.getElementById('reader-view').style.display = 'none';
    document.getElementById('search-view').style.display = 'none';
    document.getElementById('error-view').style.display = 'none';
    document.getElementById('author-view').style.display = 'none';
    document.getElementById('projects-view').style.display = 'none';
    hideCardViews();
    document.getElementById('sidebar-tree-container').style.display = 'block';

    // Reset About the Author link styles
    document.getElementById('about-author-link').className = 'flex items-center gap-md p-3 text-on-surface-variant hover:bg-surface-container-high rounded-lg transition-colors';

    // Auto switch category matching the loading file path
    const matchedCat = categories.find(c => filePath.startsWith(c.dir));
    if (matchedCat) {
        if (matchedCat.locked) {
            showToast(`The ${matchedCat.name} path is currently locked.`, 'warning');
            goHome();
            return;
        }
        selectCategory(matchedCat.name);
        highlightActiveFileInSidebar(filePath);
    }

    // Set up interactive breadcrumbs
    const breadcrumbsContainer = document.getElementById('breadcrumbs');
    breadcrumbsContainer.innerHTML = '';

    const homeSpan = document.createElement('span');
    homeSpan.innerText = 'Home';
    homeSpan.className = 'cursor-pointer hover:text-primary transition-colors';
    homeSpan.addEventListener('click', goHome);
    breadcrumbsContainer.appendChild(homeSpan);

    const parts = filePath.split('/');
    let accumulatedPath = '';

    parts.forEach((part, index) => {
        const sep = document.createElement('span');
        sep.className = 'text-on-surface-variant/40';
        sep.innerText = '/';
        breadcrumbsContainer.appendChild(sep);

        accumulatedPath = accumulatedPath ? accumulatedPath + '/' + part : part;
        const pathClosure = accumulatedPath;

        const span = document.createElement('span');
        const isLast = index === parts.length - 1;

        if (isLast) {
            const matchedFile = flattenedFiles.find(f => f.path === pathClosure);
            span.innerText = matchedFile ? matchedFile.name : part;
        } else {
            const cleanPart = part.endsWith('.md') ? part.substring(0, part.length - 3) : part;
            span.innerText = cleanPart.split(/[-_]+/).map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
        }

        if (isLast) {
            span.className = 'text-on-surface font-semibold';
        } else {
            span.className = 'cursor-pointer hover:text-primary transition-colors';
            span.addEventListener('click', () => {
                navigateToResolvedPath(pathClosure);
            });
        }
        breadcrumbsContainer.appendChild(span);
    });

    try {
        const response = await fetch(filePath);
        if (!response.ok) throw new Error('File not found');
        let fileContent = await response.text();

        const isMarkdown = filePath.toLowerCase().endsWith('.md');
        const markdownContentDiv = document.getElementById('markdown-content');

        if (isMarkdown) {
            const { meta: lessonMeta, body: lessonBody } = LessonUI.split(fileContent);
            let markdown = lessonBody;
            markdown = parseAlertBlocks(markdown);

            // Protect LaTeX math blocks from being mangled by the markdown parser.
            // marked.parse() strips/corrupts backslashes (\begin, \boxed, \downarrow, etc.),
            // so we extract math blocks first, replace with unique placeholders, parse the
            // markdown, then restore the original LaTeX for KaTeX to render correctly.
            const mathPlaceholders = [];
            // Code is matched first and left alone. Inline math follows pandoc's rule, so prices like
            // "$5 to $10" stay text: no space just inside the $ signs, no digit right after the closing one.
            markdown = markdown.replace(/(^ *(`{3,}|~{3,})[\s\S]*?^ *\2[ \t]*$|`[^`\n]+`)|\$\$([\s\S]+?)\$\$|(?<![\\$])\$(?![\s$])((?:\\.|[^$\\\n])*?)(?<![\s\\])\$(?![\d$])/gm, (match, code, fence, display, inline) => {
                if (code) return match;
                mathPlaceholders.push((display ? `$$${display}$$` : `\\(${inline}\\)`).replace(/</g, '&lt;'));
                return `%%MATH_BLOCK_${mathPlaceholders.length - 1}%%`;
            });

            let parsedHtml = marked.parse(markdown);

            // Restore the original LaTeX blocks from placeholders
            mathPlaceholders.forEach((original, index) => {
                parsedHtml = parsedHtml.replace(`%%MATH_BLOCK_${index}%%`, () => original); // a function, because "$$" in a replacement string means "$"
            });

            // If the mouse is hovering a diagram/image when navigation happens, the
            // replacement below removes it without firing 'mouseleave' — hide the
            // magnifier lens immediately rather than leaving it stuck on screen.
            document.getElementById('mag-lens')?.classList.remove('active');
            document.body.classList.remove('mag-on');
            zoomHideLens();
            markdownContentDiv.innerHTML = parsedHtml;

            // Convert mermaid code blocks into renderable <pre class="mermaid"> elements
            // marked outputs: <pre><code class="language-mermaid">...diagram code...</code></pre>
            // mermaid needs: <pre class="mermaid">...diagram code...</pre>
            markdownContentDiv.querySelectorAll('pre > code.language-mermaid').forEach(codeEl => {
                const pre = codeEl.parentElement;
                const diagramSource = codeEl.textContent;
                const mermaidPre = document.createElement('pre');
                mermaidPre.className = 'mermaid';
                mermaidPre.textContent = diagramSource;
                pre.replaceWith(mermaidPre);
            });

            Prism.highlightAllUnder(markdownContentDiv);

            // Render Mermaid Diagrams
            const mermaidNodes = markdownContentDiv.querySelectorAll('pre.mermaid');
            if (mermaidNodes.length > 0) {
                loadMermaid()
                    .then(() => mermaid.run({ nodes: [...mermaidNodes].filter(n => n.isConnected) })) // the reader may have moved on while it loaded
                    .catch(err => console.error('Mermaid rendering error:', err));
            }

            addCopyButtons();
            fixRelativeImages();
            setupProjectCardFilters(markdownContentDiv);

            // Wait for mermaid to finish rendering, then init lightbox
            setTimeout(() => { initZoomLightbox(); }, 500);

            // Math LaTeX Auto-Render
            renderMathInElement(markdownContentDiv, {
                delimiters: [
                    { left: '$$', right: '$$', display: true },
                    { left: '\\(', right: '\\)', display: false },
                    { left: '\\[', right: '\\]', display: true }
                ],
                throwOnError: false
            });

            LessonUI.render(lessonMeta, filePath, lessonBody);
            buildTOC();
            makeQuizInteractive();
            makeInterviewInteractive();

            if (pendingReviseTour) {
                pendingReviseTour = false;
                // Let the quiz DOM (built synchronously above) settle before spotlighting it.
                setTimeout(startReviseTour, 150);
            }
        } else {
            // Render as code sandbox view
            const fileName = filePath.split('/').pop();
            const lang = getLanguageFromExtension(filePath);
            const icon = getIconForFile(filePath);
            const escapedCode = escapeHtml(fileContent);

            const sandboxHtml = `
                <div class="code-sandbox-viewer bg-surface-container-low border border-outline-variant rounded-xl overflow-hidden shadow-lg my-6">
                    <div class="flex items-center justify-between px-4 py-3 bg-surface-container-high border-b border-outline-variant/60 select-none">
                        <div class="flex items-center gap-3">
                            <div class="flex gap-1.5">
                                <span class="w-3 h-3 rounded-full bg-[#ff5f56]"></span>
                                <span class="w-3 h-3 rounded-full bg-[#ffbd2e]"></span>
                                <span class="w-3 h-3 rounded-full bg-[#27c93f]"></span>
                            </div>
                            <div class="w-[1px] h-4 bg-outline-variant/60 mx-1"></div>
                            <div class="flex items-center gap-2">
                                <span class="material-symbols-outlined text-base text-primary/70">${icon}</span>
                                <span class="font-label text-sm font-semibold text-on-surface">${fileName}</span>
                            </div>
                        </div>
                        <div class="flex items-center gap-3">
                            <span class="px-2 py-0.5 text-[10px] font-bold font-label uppercase tracking-wider rounded bg-primary/10 text-primary border border-primary/20">${lang}</span>
                            <button class="sandbox-copy-btn flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold font-label bg-surface-container hover:bg-primary hover:text-on-primary border border-outline-variant text-on-surface-variant rounded-md transition-all">
                                <span class="material-symbols-outlined text-xs">content_copy</span>
                                <span>Copy</span>
                            </button>
                        </div>
                    </div>
                    <div class="relative max-h-[75vh] overflow-auto">
                        <pre class="line-numbers !m-0 !bg-transparent font-mono text-sm leading-relaxed"><code class="language-${lang}">${escapedCode}</code></pre>
                    </div>
                </div>
            `;
            markdownContentDiv.innerHTML = sandboxHtml;

            // Attach event listener for the copy button
            const copyBtn = markdownContentDiv.querySelector('.sandbox-copy-btn');
            if (copyBtn) {
                copyBtn.addEventListener('click', () => {
                    navigator.clipboard.writeText(fileContent).then(() => {
                        const iconSpan = copyBtn.querySelector('.material-symbols-outlined');
                        const textSpan = copyBtn.querySelector('span:not(.material-symbols-outlined)');

                        iconSpan.innerText = 'check';
                        textSpan.innerText = 'Copied!';
                        copyBtn.classList.add('bg-success', 'text-white', 'border-success');

                        setTimeout(() => {
                            iconSpan.innerText = 'content_copy';
                            textSpan.innerText = 'Copy';
                            copyBtn.classList.remove('bg-success', 'text-white', 'border-success');
                        }, 2000);
                    });
                });
            }



            // Highlight the code block
            Prism.highlightAllUnder(markdownContentDiv);

            // Empty TOC for code files
            const tocNav = document.getElementById('toc-nav');
            if (tocNav) tocNav.innerHTML = '';
        }

        updateReaderDoneBtn();

        document.getElementById('reader-view').style.display = 'grid';
        window.scrollTo({ top: 0 });
        document.getElementById('progress-bar').style.width = '0%';
    } catch (err) {
        console.error(`Error loading file ${filePath}:`, err);
        document.getElementById('error-view').style.display = 'flex';
    }
}

// Table of Contents Builder and Scrollspy
function buildTOC() {
    const container = document.getElementById('markdown-content');
    const tocNav = document.getElementById('toc-nav');
    tocNav.innerHTML = '';

    const headings = Array.from(container.querySelectorAll('h2, h3'))
        .filter(h => !h.closest('.readme-hero, .dz, .sp'));

    const asideElement = document.querySelector('aside.hidden.xl\\:block');
    if (headings.length === 0) {
        if (asideElement) asideElement.style.display = 'none';
        return;
    } else {
        if (asideElement) asideElement.style.display = '';
    }

    const seenSlugs = {};
    headings.forEach((heading, index) => {
        let slugId = heading.innerText
            .toLowerCase()
            .trim()
            .replace(/\s+/g, '-')
            .replace(/[^\w\-]+/g, '')
            .replace(/\-\-+/g, '-')
            .replace(/^-+/, '')
            .replace(/-+$/, '');

        if (slugId) {
            if (seenSlugs[slugId]) {
                seenSlugs[slugId]++;
                slugId = `${slugId}-${seenSlugs[slugId]}`;
            } else {
                seenSlugs[slugId] = 1;
            }
        }

        const id = heading.getAttribute('id') || slugId || `toc-heading-${index}`;
        heading.setAttribute('id', id);

        const a = document.createElement('a');
        a.href = `#${id}`;
        a.innerText = heading.innerText;

        if (heading.tagName.toLowerCase() === 'h3') {
            a.className = "toc-link block text-xs text-on-surface-variant hover:text-primary transition-colors pl-md py-1 border-l border-outline-variant";
        } else {
            a.className = "toc-link block text-sm text-on-surface-variant hover:text-primary transition-colors py-1";
        }

        a.addEventListener('click', (e) => {
            e.preventDefault();
            heading.scrollIntoView({ behavior: 'smooth' });
        });

        tocNav.appendChild(a);
    });

    if (window.tocObserver) {
        window.tocObserver.disconnect();
    }

    window.tocObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const id = entry.target.getAttribute('id');
                document.querySelectorAll('.toc-link').forEach(link => {
                    link.classList.remove('text-primary', 'font-bold');
                    link.classList.add('text-on-surface-variant');
                    if (link.getAttribute('href') === `#${id}`) {
                        link.classList.add('text-primary', 'font-bold');
                        link.classList.remove('text-on-surface-variant');
                        link.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                    }
                });
            }
        });
    }, {
        root: null,
        rootMargin: '-80px 0px -60% 0px',
        threshold: 0.1
    });

    headings.forEach(h => window.tocObserver.observe(h));
}

// Live Search Handler
// Lesson headings per page (built by scripts/build-index.js), fetched on the first search
let searchHeadings = null;
function loadSearchHeadings() {
    return searchHeadings ||= fetch('search-index.json').then(r => r.ok ? r.json() : {}).catch(() => ({}))
        .then(h => (loadSearchHeadings.data = h));
}

// Words people type around the topic ("what is docker", "how do I use a GPU")
const SEARCH_FILLER = new Set('a an and the of in on for to is are was do does did i my me you we it what whats how why when which where who can should use using explain tell about vs with'.split(' '));

// Pages where every searched word starts a word in the title, path or headings; best match first.
function searchLessons(query, headings) {
    const all = query.toLowerCase().match(/[a-z0-9+#.]+/g) || [];
    const words = all.map(w => w.replace(/\.+$/, '')).filter(w => w && !SEARCH_FILLER.has(w));
    if (!words.length) return [];
    const text = s => ' ' + s.toLowerCase().replace(/[^a-z0-9+#.]+/g, ' ') + ' ';
    const phrase = words.join(' ');
    return flattenedFiles.filter(f => f.path.endsWith('.md')).map(f => {
        const title = text(f.name), where = text(f.path), heads = text((headings[f.path] || []).join(' '));
        let score = title.includes(` ${phrase} `) ? 6 : title.includes(` ${phrase}`) ? 4 : heads.includes(` ${phrase} `) ? 3 : 0;
        for (const w of words) {
            const hit = title.includes(` ${w}`) ? 4 : where.includes(` ${w}`) ? 2 : heads.includes(` ${w}`) ? 1 : 0;
            if (!hit) return null;
            score += hit;
        }
        // Lessons and module pages before exercises, quizzes and cheat sheets
        if (/\/(exercises|quizzes|build-lab|resources|projects)\//.test(f.path)) score -= 2;
        else if (/\/readme\.md$/i.test(f.path)) score += 1;
        return { f, score };
    }).filter(Boolean).sort((a, b) => b.score - a.score).map(r => r.f);
}

function handleSearch(query) {
    query = query.trim().toLowerCase();

    const homeView = document.getElementById('home-view');
    const readerView = document.getElementById('reader-view');
    const searchView = document.getElementById('search-view');
    const errorView = document.getElementById('error-view');
    const authorView = document.getElementById('author-view');

    if (!query) {
        if (currentFilePath === 'README.md') {
            homeView.style.display = 'block';
            readerView.style.display = 'none';
            authorView.style.display = 'none';
            setQuickReviseVisible(false);
        } else if (window.location.hash === '#about') {
            homeView.style.display = 'none';
            readerView.style.display = 'none';
            authorView.style.display = 'block';
            setQuickReviseVisible(false);
        } else {
            homeView.style.display = 'none';
            readerView.style.display = 'grid';
            authorView.style.display = 'none';
            setQuickReviseVisible(!isBuildPath(currentFilePath));
        }
        searchView.style.display = 'none';
        errorView.style.display = 'none';
        return;
    }

    setQuickReviseVisible(false);
    homeView.style.display = 'none';
    readerView.style.display = 'none';
    errorView.style.display = 'none';
    authorView.style.display = 'none';
    searchView.style.display = 'block';

    if (!loadSearchHeadings.data) loadSearchHeadings().then(() => { // search again once the headings are in
        const input = document.getElementById('search-input');
        if (input.value.trim().toLowerCase() === query) handleSearch(input.value);
    });
    const results = searchLessons(query, loadSearchHeadings.data || {});

    document.getElementById('search-results-count').innerText = `Found ${results.length} ${results.length === 1 ? 'result' : 'results'} for "${query}"`;

    const resultsList = document.getElementById('search-results-list');
    resultsList.innerHTML = '';

    if (results.length === 0) {
        resultsList.innerHTML = `
                    <div class="p-xl text-center text-on-surface-variant text-sm bg-surface border border-outline-variant rounded-xl">
                        No resources matched your search query. Try another keyword.
                    </div>
                `;
        return;
    }

    results.forEach(result => {
        const item = document.createElement('div');
        item.className = 'bg-surface border border-outline-variant p-lg rounded-xl hover:shadow-md hover:border-primary transition-all group flex flex-col gap-sm cursor-pointer';
        const folderPath = result.path.substring(0, result.path.lastIndexOf('/')) || 'Root';

        item.innerHTML = `
                    <h3 class="font-display text-xl text-on-surface group-hover:text-primary transition-colors">${result.name}</h3>
                    <div class="flex items-center gap-2 text-xs font-label text-on-surface-variant uppercase tracking-wider">
                        <span class="material-symbols-outlined text-sm">folder</span>
                        <span>${folderPath}</span>
                    </div>
                `;

        item.addEventListener('click', () => {
            window.location.hash = toHash(result.path);
            document.getElementById('search-input').value = '';
        });

        resultsList.appendChild(item);
    });
}

// Premium Toast Notification helper
function showToast(message, type = 'info', duration = 3500) {
    let container = document.getElementById('toast-container');
    if (!container) {
        container = document.createElement('div');
        container.id = 'toast-container';
        container.className = 'toast-container';
        document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    let iconName = 'info';
    if (type === 'error') iconName = 'error';
    else if (type === 'warning') iconName = 'warning';
    else if (type === 'success') iconName = 'check_circle';

    toast.innerHTML = `
        <span class="material-symbols-outlined text-lg">${iconName}</span>
        <span class="font-label text-sm font-semibold">${message}</span>
    `;

    container.appendChild(toast);

    // Trigger reflow to start transition
    setTimeout(() => {
        toast.classList.add('show');
    }, 10);

    // Fade out and remove toast
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => {
            toast.remove();
        }, 300);
    }, duration);
}

// AI Skills popover (header): switch agent tab; copy an install command, tick the icon for 2s.
document.addEventListener('click', e => {
    const tab = e.target.closest('.skp-tabs [data-tab]');
    if (tab) {
        tab.closest('.skills-pop').dataset.tab = tab.dataset.tab;
        tab.parentElement.querySelectorAll('[role="tab"]').forEach(t => t.setAttribute('aria-selected', t === tab));
        return;
    }
    const btn = e.target.closest('.skp-copy');
    if (!btn) return;
    const icon = btn.querySelector('.material-symbols-outlined');
    navigator.clipboard?.writeText(btn.previousElementSibling.textContent).then(() => {
        btn.classList.add('copied'); icon.textContent = 'check';
        setTimeout(() => { btn.classList.remove('copied'); icon.textContent = 'content_copy'; }, 2000);
    }, () => showToast('Copy blocked by the browser', 'error'));
});
