# **Research and development plan: Visual AI Fine-Tuning Studio**

My recommendation is to build a **desktop-first, visual AI training application**, using Burn as one of its core machine-learning engines and Hugging Face as the model and dataset ecosystem.

The objective should be to make fine-tuning accessible to somebody aged 10 or older without requiring knowledge of Python, Rust, CUDA, machine-learning terminology or command-line tools.

A user should be able to:

1. Find and download a model from Hugging Face.
2. Import an existing model from their computer.
3. Select what they want to teach it.
4. Upload text, images or other training data.
5. Choose a training method through simple visual controls.
6. Start training and watch its progress.
7. Test the trained model in a chat or visual playground.
8. Export the result in a format suitable for their chosen inference engine.

I'd approach this as a product in its own right, rather than simply a graphical wrapper around a training command.

## **1. Initial technology assessment**

[Building a cross platform Rust CI/CD pipeline with GitHub Actions](https://images.openai.com/static-rsc-4/AIBv059WEUbUQJJxX5ILTs3wLPBOexEPkq12X3rnJVCz1eIfqPv5RGBKMJpBeqo2114TUE1XKqSk0_7AdyS6Blj7aWXxQiWHjYypGEmZTSBw8wvpEwji9k8kUvworAhMgY_SCXFUxg3_xJb8gIqgJ7ED9Yhyu_AA2vinS71MhOE?purpose=inline)

**Burn**

Core machine-learning framework

Strong foundation for native Rust training

0.22.x

Source: [Burn official documentation](https://burn.dev/docs/burn/?utm_source=chatgpt.com).

Burn is a serious candidate because it already provides tensors, automatic differentiation, neural network modules, optimisers, data loading, model storage and a training environment.

It supports multiple execution backends:

| Backend    | Hardware                        |
| ---------- | ------------------------------- |
| CUDA       | NVIDIA GPUs                     |
| ROCm       | AMD GPUs                        |
| Metal      | Apple GPUs                      |
| Vulkan     | Compatible GPUs                 |
| WGPU       | Cross-platform graphics compute |
| WebGPU     | Browser-compatible compute      |
| CubeCL CPU | CPU execution                   |
| Flex       | Pure Rust CPU execution         |

It also provides backend selection at runtime, allowing the same model implementation to target different hardware.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://burn.dev\&sz=32)

Rust+1



This is particularly useful for an application that should run on Windows, Linux and macOS.

### **Important limitation**

Burn is not a drop-in replacement for Hugging Face Transformers.

There is a significant difference between:

- Training a neural network using Burn.
- Importing an arbitrary pretrained Hugging Face model.
- Fine-tuning an existing LLM using LoRA.
- Fine-tuning a vision-language model with images and text.

Burn supplies the underlying training infrastructure, but we should not assume that every Hugging Face architecture, tokenizer, pretrained model or PEFT method can be imported and fine-tuned automatically.

That distinction will influence the architecture considerably.

## **2. Hugging Face integration and model formats**

We should build a proper Hugging Face integration rather than simply allowing people to paste repository URLs.

[What is Hugging Face, and how can it be used? | DS](https://images.openai.com/static-rsc-4/ftGjMz8aaGm32ZGnVx5M0EGTzAKg9PILOpa3qQmS6jOBfJtplu2LsYy68raJnO4rdHJF1yvh9G1v44iez9mPGqxxqluxlFWgDes79eVsaBa6UsE67urh_F6JmGFLZVM_8f1D4w095tnFW8MrVTmWB4eXnM1wM3TBr0FKsSf3Sdw?purpose=inline)

[Hugging Face Image Classification: A Comprehensive Guide With Examples | DataCamp](https://images.openai.com/static-rsc-4/ol_0YIrDyS5o2IFDVQ_K9Ln2KFmI1WGn6k7aWwQkDdtHXRQIz_rrg_5PDSDmgMa-KeOg8jWzX3QaCw70TCNwcAONka4FEmIRMDUg1iU8ZhPMvuj4elrIPmbRGb0lmyXsMfv8zNCLVDkjq4lK4ULrwlG0kbBnZuqQzCcj9sDPukE?purpose=inline)

[Image dataset - a datasets-examples Collection](https://images.openai.com/static-rsc-4/JgIvxO9uw53FwTaq1cQGFdPoQV4WNZSc6g1LBCy4OMOKctvpWTeKA6sdebXSvZbuI0cfTHGywaNIsW6IQ0UqaXsFyutex230IMb4rk11r2dloHlmTQ29iWpx8TNcHCSe3zj3Ts3PMkeT_8nOSu5Ffw8FP7ZkF1NwNGQ2sHak4sU?purpose=inline)

9

The integration should have four separate responsibilities.

**A. Model discovery**

Use the Hugging Face Hub APIs to provide:

- Search by model name, publisher and task.
- Browse models by text, vision, audio and multimodal capability.
- Display model size, architecture, license and supported formats.
- Check whether a model is gated or requires authentication.
- Check hardware requirements before downloading.
- Download individual files or complete model repositories.
- Cache models locally and resume interrupted downloads.

Hugging Face model repositories commonly contain:

| File                           | Purpose                          |
| ------------------------------ | -------------------------------- |
| `config.json`                  | Model architecture configuration |
| `model.safetensors`            | Model weights                    |
| `model.safetensors.index.json` | Weight shard mapping             |
| `tokenizer.json`               | Tokenization                     |
| `tokenizer_config.json`        | Tokenizer configuration          |
| `generation_config.json`       | Generation defaults              |
| `preprocessor_config.json`     | Image/audio preprocessing        |

Not every repository contains every file.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1



**B. Multiple model formats**

This is the compatibility strategy I recommend:

| Format            | Import                           | Fine-tune                              | Export |
| ----------------- | -------------------------------- | -------------------------------------- | ------ |
| Safetensors       | Yes                              | Yes, supported architectures           | Yes    |
| PyTorch `.bin`    | Yes                              | Yes, supported architectures           | Yes    |
| GGUF              | Yes, inference-compatible models | Backend-dependent; not universal       | Yes    |
| ONNX              | Yes, compatible architectures    | Limited; not the initial training path | Yes    |
| Burnpack          | Yes                              | Yes, Burn-compatible models            | Yes    |
| LoRA adapters     | Yes, compatible base model       | Continue training where supported      | Yes    |
| Diffusers formats | Yes, supported pipelines         | Yes, with appropriate training engine  | Yes    |

An important distinction: being able to read a model file does not mean we can automatically fine-tune the architecture inside it.

For GGUF specifically, I would implement:

1. Discover GGUF repositories.
2. Download and inspect GGUF metadata.
3. Identify the corresponding original model and architecture.
4. Find compatible original training weights.
5. Train from those weights using an appropriate engine.
6. Export the result to GGUF.
7. Optionally create a separate LoRA adapter.

The GGUF export process should support quantisation choices such as Q4, Q5, Q8 and F16 where the underlying converter supports them.

This follows the established Unsloth-to-GGUF workflow used for deployment with llama.cpp and LM Studio.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://unsloth.ai\&sz=32)

Unsloth Documentation+2



**C. Training methods**

The application should hide most technical complexity but expose the training method through a simple advanced settings panel.

| Method                        | What the user sees                             |
| ----------------------------- | ---------------------------------------------- |
| LoRA                          | Teach a model with a small add-on              |
| QLoRA                         | Teach a compressed model using less GPU memory |
| Full fine-tuning              | Update the model itself                        |
| Transfer learning             | Adapt an existing vision model                 |
| Supervised fine-tuning (SFT)  | Teach with examples of questions and answers   |
| Preference optimisation (DPO) | Teach which answers are better                 |
| Reinforcement learning        | Learn through rewards                          |

For LLM fine-tuning, LoRA and QLoRA should be our defaults. Hugging Face PEFT supports adapter-based training, and QLoRA allows a quantised base model to remain frozen while its adapters are trained.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+2



**D. Dataset integration**

We need both local datasets and Hugging Face datasets.

Supported initial file types should include CSV, JSON, JSONL, TXT, Parquet, JPG, JPEG, PNG, WAV and MP3, with more formats added as task-specific processors become available.

Hugging Face Datasets already provides common loaders for image and audio folders, as well as standard tabular formats. It also supports streaming large datasets instead of downloading everything first.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+2



## **3. Training modalities**

I would build the application around training tasks, rather than around file extensions.

This means the interface asks what the model should learn, then selects an appropriate training pipeline.

[Enterprise ChatGPT: Converse AI by Cerebro | AiFA Labs](https://images.openai.com/static-rsc-4/c3sNADZztb7ynsl94avBTP1S7uYsEEI7C1MWYc-9w-55x82MHl75RNAvcKoc8CpjF4dW0nORUWpsv8dVXKNegA6sptm8GvDqCgF42CeUckHquRsqR_9KpLNNFQHHVsLvti-PkHvf9e8Zi84_bYR7j6ojepeakMAIn_6culKUU7c?purpose=inline)

**Text and language**

First release

Chatbots, instruction following, classification, summarisation, translation, coding and domain-specific assistants.

[TensorFlow Classify Images of Cats and Dogs by Using Transfer Learning | by Nutan | Medium](https://images.openai.com/static-rsc-4/tjwQN1huK_R0SzrJW0MTlUW4Uz0gTWzmsHAPh4ry3GswJ-QLSHgqAnnR5Rwgfpa0E2OUnO6C3GjFjrlicHTlgZ_JwpMEWQnLwJt0rXReJIH1m5qt4gLN89_aha0VGkXXCKoAHmW-wXYjT3ci59UGc4nzLj7-Cjqqm4dlx3s6Id4?purpose=inline)

**Images and computer vision**

First release

Image classification, object detection, image segmentation and image-text understanding.

[OpenAI Real Time API for audio transcription using gpt-4o-transcribe | Medium](https://images.openai.com/static-rsc-4/mIoDXTPRUt7_5C2ilB3EtT7qI_jgIu-rX2mD5Yp_PNTUo18pzbrwcet5NrP2ACKqfnGJ_s83TYyskFhwNL1XHCApHV5W4KY60AcEhEJPh0ttUwV41UHi1RNnP11vHzRqkjVC26pYVodogIkCg2j21NB1F8ZoTMg6N1FQJq7-M9E?purpose=inline)

**Audio and speech**

Second release

Speech recognition, audio classification, transcription and text-to-speech adaptation.

[Multimodal AI: The Future of Unified Intelligence Across Text, Image, Audio & Video](https://images.openai.com/static-rsc-4/PdICpPIbViFCHQuhkIp9t90WuPRQzwSGpN59N8bKI_itBLrmCVaH2cGj1XjxuuaeDJddeBSZ-8F-WN2fGJVgFIunl8XmIjXrcuGV7ILRUX5s-jiQ7vvgkfNxdDSci5n6HSuHA8oxjaE_qwh8MkJ7168AbVhBHCbEH1DDjuXHugI?purpose=inline)

**Multimodal and video**

Later release

Video understanding, image and text conversations, multi-image reasoning and combined audio/video tasks.

The text and image-text combination is a particularly useful starting point. Hugging Face TRL already documents supervised fine-tuning for models accepting single images or multiple images alongside text.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Hugging Face+1



We should avoid implementing every architecture ourselves. Instead, register supported combinations of model architecture, training task, dataset schema and training engine.

That gives us a foundation for adding new models without rewriting the graphical interface.

## **4. Existing competition: important finding**

There is already a substantial product in this space: Unsloth Studio.

[Unsloth - Train and Run Models Locally](https://images.openai.com/static-rsc-4/ROkQ1g6xsxM-56WNP3XcGkpCw-0VrZbn5BlDt1bn9EF3bMMn3ttpF9gBV6bMJ4mvlXvVdcx86uWHpcIJw9tFUmLSolRzK-_l3slHguZ772C4erBi3Oej_rr9j8BfV1XsUtuh_AkwUoNjei_yTXv7Wt5O2QAXO-mD19DKcaF-a10?purpose=inline)

7

Unsloth now provides a local graphical application with no-code model training, model discovery, GGUF support, multimodal workflows, dataset processing and model export.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://unsloth.ai\&sz=32)

Unsloth Documentation+2



This changes my recommendation.

We should not build another generic model downloader with a training button. That would put us directly against a mature and actively developed project.

Instead, I would differentiate around:

- A genuine Rust/Burn-based training and compute ecosystem.
- A very simple, guided educational experience.
- Training workflows understandable to children aged 10+.
- A unified architecture for text, images, audio and future modalities.
- Visual dataset preparation and model experimentation.
- Local-first operation, without requiring subscriptions or external AI services.
- A clear extension API for adding new model families and training engines.

Unsloth should become one of the projects we benchmark against, alongside the Hugging Face ecosystem, rather than something we try to replicate feature-for-feature.

## **5. Recommended application architecture**

I recommend a **Rust-first application with interchangeable training engines**.

Trying to implement every training algorithm and model architecture in Burn from day one would create unnecessary work and delay the product.

Instead, the application owns the user experience, model registry, hardware detection, datasets, job management and export workflow. Individual engines handle the actual training.

### **Technology stack**

| Component             | Technology                            | Responsibility                           |
| --------------------- | ------------------------------------- | ---------------------------------------- |
| Desktop application   | Tauri 2                               | Windows, Linux and macOS                 |
| Frontend              | Vue 3 + TypeScript                    | Application interface                    |
| UI components         | Ionic Vue                             | Accessible controls and guided workflows |
| Core                  | Rust                                  | Application orchestration                |
| ML framework          | Burn                                  | Native Rust training                     |
| LLM training          | Transformers + PEFT + TRL             | LLM fine-tuning                          |
| Training optimisation | Unsloth (optional adapter)            | Optimised supported workloads            |
| Model discovery       | Hugging Face Hub API                  | Models, files and metadata               |
| Dataset processing    | Hugging Face Datasets                 | Dataset import and preparation           |
| Tokenisation          | Hugging Face Tokenizers               | Text preprocessing                       |
| Image processing      | Burn Vision / Python vision libraries | Image datasets                           |
| Local database        | SQLite                                | Projects, jobs and metadata              |
| File storage          | Local filesystem                      | Models, datasets and checkpoints         |
| GGUF conversion       | llama.cpp-compatible tooling          | Model export                             |
| Inference testing     | llama.cpp / compatible runtimes       | Testing exported models                  |

Tauri supports bundling separate executables as sidecars, including Python applications. This gives us a clean way to manage training processes without putting machine-learning dependencies inside the graphical application itself.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://v2.tauri.app\&sz=32)

Tauri



### **Architecture diagram**

```
Vue 3 + Ionic Vue InterfaceTauri 2 ApplicationRust Core and JobOrchestratorHugging Face IntegrationModel and Task RegistryHardware DetectionSQLite Project DatabaseLocal Model and DatasetStorageTrainin
(Model Playground)
```


### **Critical architectural decision: the engine interface**

Every training backend should implement the same application contract.

Conceptually:

```
pub trait TrainingBackend {
    fn id(&self) -&gt; &'static str;

    fn capabilities(&self) -&gt; Vec&lt;ModelCapability&gt;;

    fn detect_devices(&self) -&gt; Result&lt;Vec&lt;DeviceInfo&gt;&gt;;

    fn inspect_model(
        &self,
        model: &ModelReference,
    ) -&gt; Result&lt;ModelCompatibility&gt;;

    fn validate_job(
        &self,
        job: &TrainingJob,
    ) -&gt; Result&lt;ValidationReport&gt;;

    fn start(
        &self,
        job: &TrainingJob,
    ) -&gt; Result&lt;JobHandle&gt;;

    fn cancel(&self, job_id: JobId) -&gt; Result&lt;()&gt;;
}
```

This is an architectural sketch rather than a complete implementation.

The frontend should never need to know whether a particular model is being trained through Burn, Transformers or another backend.

It should receive standardised events:

- Training started.
- Model loaded.
- Dataset prepared.
- Current training step.
- Loss and validation metrics.
- GPU memory and utilisation.
- Checkpoint saved.
- Training completed or failed.

The Rust orchestrator can communicate with individual workers through a versioned JSON protocol over standard input/output or local sockets.

This also means we can add a new backend without rebuilding the entire application.

## **6. Designing the interface for children aged 10+**

This is probably the most important product requirement.

I would avoid presenting a traditional machine-learning configuration screen as the default experience.

The interface should feel like an educational workshop.

Working concept:

**AI Workshop**

Beginner mode

# **What would you like to teach your AI?**

Choose something to get started. You can change your mind later.

[AI in Education: Transforming Learning and Teaching Methods](https://images.openai.com/static-rsc-4/s716QvQzMt0Au4K2tOpxsDVPfVDgNjPYXLgAGS_vHwbjA0ttT9aL3uEml2KD2rxxwWb1oEAuxKWWqbHv2Z9VLU72F5wggndz0T2Aa2wYSTQHWJQjTIjovGuKY7hGVgIPNzs1A0Hu_GO1hm-Y7XpYo0U2_ntCvYtA_TUGyVEpBR0?purpose=inline)

**Teach it to talk**

Questions, answers, conversations and stories

[What Is Artificial Intelligence? A Beginner’s Friendly Guide (Part 1) | by BE Tosan | Medium](https://images.openai.com/static-rsc-4/idEgH2dISDJgVIKsi1mG5XXRrY7tZcr2ZRmyIwreQWYd8xLGaTlU-JmIZgAnVuNJFmBxN100o7YdNZqw-d9edh6h8gH9TkTmhBYnViTLpM1JWDVuVwX_SY-wVF-mskMDOSdc7LwoCfs4dSKaYgly_VH8cVdXhkdvlwlcLsQv_mg?purpose=inline)

**Teach it to see**

Recognise pictures, animals and objects

[AI Voice Assistant Microphone and Sound Wave](https://images.openai.com/static-rsc-4/nOikF_8P9HyBcz9y2eLNd7I_NatLTwPpbbClfGr4AWkeDgFcx905ZYoNLLH8W82_UcyXM-lmup9YkTOO-UIQqD3fwpOWgwczP0t8KFG3gux_4Jk4L7Yj190wFehQTnEj5JF_GsXUcpr0FgpxrShhEi3wX_hgM8ur5I3AxexcPwLKOR_x_vVTJ-t2inFAfY7C?purpose=inline)

**Teach it to listen**

Understand sounds and speech

[Як Al допомагає у навчанні та творчості | Статті Академії SMARTUM | Блог](https://images.openai.com/static-rsc-4/wPFwcOidzx8RP_L79XkQGb9H1axcso4ttoeKTEr1cnT-hns7wIG6mkuYXmdDOuqNQU2uh8dGsEm4jE46psXemIffqHGvE5bSk4A_ByOqbXhOQbV1HvFu80OxVC2FWJwDR4gLOlvouwn0PODef-B9hm0itXSTVFWs6CvDcv0b6sA?purpose=inline)

**Teach it combinations**

Understand pictures and words together

**Your projects**

No projects created yet

Conceptual home-screen direction, not a finished UI design.

### **Proposed learning workflow**

1. **Step 1 — Choose your goal**

   "What should your AI learn?"

   The user chooses text, images, audio or multimodal.
2. **Step 2 — Choose a model**

   Show compatible Hugging Face models with their pictures, sizes, descriptions and hardware requirements.

   Rather than exposing architecture names, explain what each model is good at.
3. **Step 3 — Give it examples**

   Drag and drop files, select Hugging Face datasets or use prepared example datasets.

   Show the examples as cards so that children can understand what they are teaching.
4. **Step 4 — Prepare the training**

   Automatically check the dataset, find mistakes, explain how much computer memory is needed and recommend suitable settings.

   Give three presets: Quick, Balanced and Higher Quality.
5. **Step 5 — Start teaching**

   A visual training screen showing progress, simple explanations and actual hardware usage.

   Advanced settings remain available behind an expandable section.
6. **Step 6 — Test your AI**

   Let users compare the original model and the trained model side by side.

   Show where it improved and where it still makes mistakes.
7. **Step 7 — Save and share**

   Download the model, export its adapter, convert to GGUF where supported, or publish to Hugging Face after explicit confirmation.

### **Example of the training experience**

Instead of exposing these settings immediately:

- Learning rate
- Gradient accumulation
- LoRA rank
- Warm-up ratio
- Weight decay
- Epochs
- Batch size

We show:

**How much training should we do?**

**Quick**

A small experiment to see what happens.

**Balanced**

Good starting point for most projects.

**Higher quality**

More training, potentially better results and more computer resources.

Illustrative preset selection. Actual parameters will depend on the model and available hardware.

Balanced preset

The underlying engine translates these selections into actual parameters after compatibility and memory checks.

Use Ionic components such as `ion-card`, `ion-button`, `ion-item`, `ion-accordion`, `ion-progress-bar`, `ion-modal` and `ion-segment`.

Keep the controls large, accessible and consistent. Include explanations beside technical terms, but do not fill the screen with educational text.

## **7. Hardware detection and training feasibility**

This needs to be implemented early.

The application must understand the computer before recommending a model or starting training.

**Example: computer compatibility panel**

**GPU**

Detected

NVIDIA GPU · 8 GB VRAM

**System memory**

112 GB

**GPU backend**

CUDA

**Training precision**

Hardware dependent

**Recommended model settings**

The application should calculate these dynamically after inspecting the model, context length, precision and training method.

The compatibility service should detect:

| Resource   | Detection                          |
| ---------- | ---------------------------------- |
| NVIDIA     | CUDA and available VRAM            |
| AMD        | ROCm / Vulkan capabilities         |
| Intel      | Vulkan / compatible compute        |
| Apple      | Metal                              |
| CPU        | Architecture and SIMD capabilities |
| RAM        | Available system memory            |
| Storage    | Free disk space and model cache    |
| GPU driver | Driver and compute compatibility   |

Most importantly, we need a training memory estimator.

For a selected model it should estimate:

- Base model memory.
- Trainable parameter memory.
- Optimiser state memory.
- Gradient memory.
- Activation memory.
- Context-length overhead.
- Batch-size overhead.
- Checkpoint and temporary storage requirements.

This should use measured backend profiles rather than presenting theoretical numbers as guarantees.

**My recommendation:** make 8 GB VRAM a first-class test configuration. Support smaller models, quantised training where compatible, low batch sizes and gradient accumulation. Larger models should be rejected or clearly marked as unsuitable before downloading several gigabytes.

## **8. Development roadmap**

I would divide development into six main milestones.

**Milestone 0 — Technical proof of concept**

Must do first

Validate the most important assumptions before committing to the full architecture.

- Build one small Burn training example using GPU acceleration.
- Import Safetensors into a Burn-defined architecture.
- Train one small Hugging Face LLM with LoRA/QLoRA.
- Save, reload and resume a training checkpoint.
- Export the fine-tuned model to GGUF.
- Test hardware detection.
- Prove Tauri can start, monitor and stop a training worker.

**Acceptance:** complete the entire training-export-test process on a local machine.

**Milestone 1 — Application foundation**

- Tauri + Vue + Ionic project.
- Rust job orchestration.
- SQLite project management.
- Hugging Face authentication and discovery.
- Model downloading and caching.
- Model architecture and capability registry.
- GPU detection and compatibility checks.
- Worker process protocol.

**Acceptance:** the user can discover, download and organise supported models without using the terminal.

**Milestone 2 — First training functionality**

First usable release

- Guided training wizard.
- Text dataset import and validation.
- Hugging Face dataset integration.
- LLM supervised fine-tuning.
- LoRA and QLoRA.
- Live metrics and training history.
- Checkpoint management.
- Side-by-side model testing.
- Safetensors and compatible GGUF export.

**Acceptance:** a beginner can train a small language model from a local dataset and test the result.

**Milestone 3 — Computer vision**

- Image-folder import.
- Image classification.
- Visual dataset labelling.
- Image augmentation.
- Train/validation/test splitting.
- Burn-native image training.
- Compatible pretrained vision-model fine-tuning.
- Visual evaluation and export.

**Acceptance:** a beginner can teach a model to distinguish between different image classes.

**Milestone 4 — Multimodal training**

- Vision-language models.
- Single-image and multi-image conversations.
- Image captioning.
- Audio classification.
- Speech recognition.
- Text-to-speech adaptation.

Use the appropriate Hugging Face training pipelines for supported architectures.

**Acceptance:** train and evaluate compatible models using combined modalities.

**Milestone 5 — Advanced AI laboratory**

- Diffusion model fine-tuning.
- DPO and preference optimisation.
- Reinforcement learning.
- Video understanding.
- Multi-GPU training.
- Advanced Burn model implementations.
- Engine plugin SDK.
- Publishing and sharing projects.

**Acceptance:** provide extensibility for additional model families without redesigning the application.

## **9. Security, privacy and child-friendly defaults**

This requirement deserves its own engineering workstream.

The application should be designed to protect inexperienced users.

My recommendations:

| Area                | Requirement                                         |
| ------------------- | --------------------------------------------------- |
| Default operation   | Local-first                                         |
| Dataset uploads     | Never automatic                                     |
| Hugging Face tokens | Store in OS credential storage                      |
| Model execution     | Do not execute arbitrary repository code by default |
| Data retention      | Let users delete projects and datasets              |
| Publishing          | Require explicit confirmation                       |
| External services   | Clear disclosure before connecting                  |
| Training failures   | Safe cancellation and checkpoint handling           |
| UI                  | Explain what is being sent and where                |

For children, avoid social features, public dataset sharing and unnecessary accounts in the initial release.

Because the intended audience includes children in the UK, the ICO's Age Appropriate Design Code should inform product design. Its standards cover services likely to be accessed by children and include privacy by default, data minimisation, clear language and data-sharing safeguards. A proper assessment and DPIA should be part of the release preparation if the service falls within its scope.&amp;#x20;

[image](https://www.google.com/s2/favicons?domain=https://ico.org.uk\&sz=32)

ICO+2



There should also be a clear distinction between fine-tuning and giving a model access to information. If the objective is to answer questions about a collection of documents, retrieval-augmented generation (RAG) may be more appropriate than fine-tuning. The interface should explain that distinction rather than encouraging unnecessary training.

## **10. Final technical recommendations**

These are the decisions I would establish before implementation.

| Decision           | Recommendation                                         |
| ------------------ | ------------------------------------------------------ |
| Product            | Desktop-first AI training studio                       |
| Main language      | Rust                                                   |
| UI                 | Vue 3 + Ionic Vue                                      |
| Desktop runtime    | Tauri 2                                                |
| ML foundation      | Burn                                                   |
| LLM training       | Hugging Face Transformers + PEFT + TRL                 |
| Optimised training | Optional Unsloth integration                           |
| Models             | Hugging Face Hub + local imports                       |
| Training data      | Local files + Hugging Face Datasets                    |
| Main methods       | LoRA, QLoRA and full fine-tuning where supported       |
| GGUF               | Import for compatible inference; export after training |
| Database           | SQLite                                                 |
| Cloud              | Optional, never required for local training            |
| User experience    | Guided beginner mode + advanced mode                   |

### **Five major architectural risks**

1. **Burn model compatibility:** loading weights is not equivalent to implementing a trainable model. We need a tested architecture catalogue.
2. **Python dependency management:** GPU-enabled training libraries have platform-specific requirements. Workers must be separately versioned and installed.
3. **GGUF compatibility:** conversion depends on architecture and converter support. We must not promise universal export.
4. **Memory estimation:** model size alone cannot determine whether a training job fits into available VRAM.
5. **Scope:** text, images, audio, diffusion and video require different training pipelines. They should not be forced into one generic trainer.

## **11. What I would build first**

I would start with a small but complete vertical slice, not the entire application.

# **First working prototype**

One complete path through the future application.

1. Search for a supported LLM on Hugging Face.
2. Download a compatible model.
3. Import a small JSONL question-and-answer dataset.
4. Inspect and validate the examples.
5. Choose LoRA or QLoRA.
6. Train using the detected GPU.
7. Watch training progress and loss.
8. Save and reload the adapter.
9. Compare original and fine-tuned responses.
10. Export to Safetensors and compatible GGUF.

Success condition: the entire process works without writing a single line of code or opening a terminal.

**My strongest recommendation:** don't start by implementing a universal Burn-based Hugging Face model loader. Start by establishing the training engine interface and proving one complete LLM fine-tuning workflow. Then implement Burn-native image training alongside it.

That gives us a realistic route to a genuinely cross-platform Rust application without reinventing the entire machine-learning ecosystem.

The guiding product principle should be:

**Anyone should be able to teach an AI something new, understand what happened, and take their trained model away with them.**

The application should remain useful to beginners while allowing experienced ML engineers to progressively unlock more control.&amp;#x20;
</inbound_whatsapp>