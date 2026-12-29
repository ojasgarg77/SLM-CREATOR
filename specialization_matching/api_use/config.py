MODEL_TO_CATEOGRY={"1":"Openrouter","2":"Nvidia"}

OPENROUTER_MODELS=[
    "nvidia/nemotron-3.5-lightning:free",
    "liquid/lfm-3-1.7b:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "prime-intellect/intellect-4:free",
    "google/gemma-4-31b-it:free",
    "z-ai/glm-5.3:free",
    "recursive/flint-v1.1:free",
    "particle-ai/particle-1:free",
    "nvidia/nemotron-3.5-super-vl:free",
]

NVIDIA_MODELS=[
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "google/gemma-4-31b-it",
    "openai/gpt-oss-20b",
    "deepseek-ai/deepseek-v4-flash-0731",
    "deepseek-ai/deepseek-v4-pro-0813",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "google/diffusiongemma-26b-a4b-it",
    "poolside/laguna-xs-2.1",
    "mistralai/mistral-nemotron",
    "nvidia/nemotron-3-super-120b-a12b",
    "moonshotai/kimi-k3",
]

OPENROUTER_URL="https://"+"openrouter.ai"+"/api/v1"
NVIDIA_URL="https://"+"integrate.api."+"nvidia.com"+"/v1"

PROVIDER_CONFIG={
    "Openrouter":(OPENROUTER_URL,"OPENROUTER_API_KEY",OPENROUTER_MODELS,"Nvidia"),
    "Nvidia":(NVIDIA_URL,"NVIDIA_API_KEY",NVIDIA_MODELS,"Openrouter")
}
