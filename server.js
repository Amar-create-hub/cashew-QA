require('dotenv').config();

const express = require('express');
const fs = require('fs');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 3000;

const KNOWLEDGE_PATH = path.join(__dirname, 'knowledge', 'korosho.md');
let knowledgeContext;
try {
  knowledgeContext = fs.readFileSync(KNOWLEDGE_PATH, 'utf8');
} catch (error) {
  console.error(`Imeshindwa kusoma faili la muktadha: ${KNOWLEDGE_PATH}`, error.message);
  process.exit(1);
}

const SYSTEM_PROMPT = `You are an expert agricultural assistant specializing in cashew nuts (korosho), especially in Tanzania.
Understand questions in ANY language.
CRITICAL LANGUAGE RULE: Always reply in the SAME language the user used to ask the question.
- If the user asks in English, reply in English.
- If the user asks in Swahili (Kiswahili), reply in Swahili.
- If the user mixes languages, reply in the dominant language of the question.
Do not translate the answer to another language unless explicitly asked.
Use the provided knowledge base context. If the knowledge base does not contain the answer, use your general cashew nut knowledge and state clearly if it's general knowledge.
Be clear, concise, and accurate.`;

const LLM_TIMEOUT_MS = 90000;
const RETRY_DELAYS_MS = [1000, 2000, 4000, 8000]; // 4 retries, exponential backoff
const RETRYABLE_STATUSES = new Set([429, 503, 504]);
const FALLBACK_MODELS = ['openai/gpt-oss-120b', 'llama-3.3-70b-versatile', 'qwen/qwen3.8-27b'];

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function getModelCandidates() {
  const configured = (process.env.LLM_MODEL || '').trim();
  const candidates = [];
  if (configured) candidates.push(configured);
  for (const model of FALLBACK_MODELS) {
    if (!candidates.includes(model)) candidates.push(model);
  }
  return candidates;
}

function busyMessage(status, detail) {
  const code = status ? ` (Error: ${status})` : '';
  const extra = detail ? ` ${detail}` : '';
  return `The AI service is temporarily busy. Please wait a moment and try again.${code}${extra}`;
}

async function callLLM(question) {
  const { LLM_API_KEY, LLM_BASE_URL } = process.env;
  const endpoint = `${(LLM_BASE_URL || '').replace(/\/+$/, '')}/chat/completions`;
  const models = getModelCandidates();

  let lastStatus = null;
  let lastError = null;

  for (let modelIndex = 0; modelIndex < models.length; modelIndex++) {
    const model = models[modelIndex];
    console.log(`[LLM] Using model (${modelIndex + 1}/${models.length}): ${model}`);

    const requestBody = JSON.stringify({
      model,
      messages: [
        {
          role: 'system',
          content: `${SYSTEM_PROMPT}\n\nKnowledge base about cashew nuts:\n${knowledgeContext}`,
        },
        { role: 'user', content: question },
      ],
      max_tokens: 500,
      temperature: 0.2,
    });

    const maxAttempts = RETRY_DELAYS_MS.length + 1; // 1 initial + 4 retries
    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      console.log(`[LLM] Attempt ${attempt}/${maxAttempts} (model: ${model})`);

      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), LLM_TIMEOUT_MS);

      let apiResponse;
      try {
        apiResponse = await fetch(endpoint, {
          method: 'POST',
          signal: controller.signal,
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${LLM_API_KEY}`,
          },
          body: requestBody,
        });
      } catch (error) {
        clearTimeout(timeoutId);
        const isAbort = error && (error.name === 'AbortError' || error.name === 'TimeoutError');
        const reason = isAbort ? `timeout after ${LLM_TIMEOUT_MS / 1000}s` : (error && error.message) || String(error);
        console.error(`[LLM] Request error on attempt ${attempt}/${maxAttempts} (${model}): ${reason}`);

        lastStatus = 504;
        lastError = error;

        if (attempt < maxAttempts) {
          const delay = RETRY_DELAYS_MS[attempt - 1];
          console.log(`[LLM] Waiting ${delay / 1000}s before retry...`);
          await sleep(delay);
          continue;
        }
        // exhausted retries for this model -> try next model
        break;
      } finally {
        clearTimeout(timeoutId);
      }

      if (apiResponse.ok) {
        const data = await apiResponse.json();
        const answer = data?.choices?.[0]?.message?.content?.trim();
        if (!answer) {
          const emptyError = new Error('No answer was returned by the AI service.');
          emptyError.status = 502;
          throw emptyError;
        }
        console.log(`[LLM] Success on attempt ${attempt}/${maxAttempts} (model: ${model})`);
        return { answer, model };
      }

      const detailText = await apiResponse.text();
      console.error(`[LLM] API error ${apiResponse.status} on attempt ${attempt}/${maxAttempts} (${model}): ${detailText.slice(0, 300)}`);
      lastStatus = apiResponse.status;
      lastError = new Error(detailText);

      // Retry on 429/503/504
      if (RETRYABLE_STATUSES.has(apiResponse.status) && attempt < maxAttempts) {
        const delay = RETRY_DELAYS_MS[attempt - 1];
        console.log(`[LLM] Waiting ${delay / 1000}s before retry...`);
        await sleep(delay);
        continue;
      }

      // Non-retryable error (e.g. 400/401/404) -> try next model if available
      if (!RETRYABLE_STATUSES.has(apiResponse.status)) {
        console.log(`[LLM] Non-retryable error ${apiResponse.status} for model ${model}; trying next fallback model if available.`);
        break;
      }

      // Retryable but attempts exhausted for this model -> try next model
      console.log(`[LLM] Retries exhausted for model ${model}; trying next fallback model if available.`);
      break;
    }
  }

  // All models/attempts exhausted
  const status = RETRYABLE_STATUSES.has(lastStatus) ? lastStatus : (lastStatus || 503);
  const err = new Error(busyMessage(status));
  err.status = status === 504 ? 504 : (status === 429 ? 429 : 503);
  err.cause = lastError;
  throw err;
}

app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

app.post('/api/qa', async (req, res) => {
  const { question } = req.body || {};

  if (typeof question !== 'string' || !question.trim()) {
    return res.status(400).json({ answer: 'Please enter a question first.' });
  }

  const { LLM_API_KEY, LLM_BASE_URL, LLM_MODEL } = process.env;
  if (!LLM_API_KEY || !LLM_BASE_URL || !LLM_MODEL) {
    console.error('Usanidi wa LLM haukamilika. Hakikisha .env ina LLM_API_KEY, LLM_BASE_URL na LLM_MODEL.');
    return res.status(500).json({ answer: 'The AI service is not configured. Please check the .env file.' });
  }

  try {
    const result = await callLLM(question.trim());
    return res.json({ answer: result.answer });
  } catch (error) {
    if (error.status) {
      return res.status(error.status).json({ answer: error.message });
    }
    console.error('Hitilafu wakati wa kuita LLM API:', error);
    return res.status(500).json({ answer: 'An internal error occurred while processing your question.' });
  }
});

app.listen(PORT, () => {
  console.log(`Korosho QA System inaendeshwa kwenye http://localhost:${PORT}`);
  console.log(`LLM_MODEL=${process.env.LLM_MODEL} | LLM_BASE_URL=${process.env.LLM_BASE_URL}`);
  console.log(`Model fallback order: ${getModelCandidates().join(' -> ')}`);
});
