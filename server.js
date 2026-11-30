import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { loadPdfPages } from "./indexing/pdfLoader.js";
import dotenv from "dotenv";
import express from "express";
import cors from "cors";
import { agent } from "./agent.js";

dotenv.config();
const app = express();

app.use(express.json());
app.use(
  cors({
    origin: process.env.VITE_FRONTEND_URL || "http://localhost:5173",
  }),
);

// 1. Load & split PDF
const pages = await loadPdfPages("./data/MAHTAB_SHAH_RESUME_AI.pdf");

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200,
});

const splits = await splitter.splitDocuments(pages);

// 2. Embeddings setup
const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "gemini-embedding-001",
  apiKey: process.env.GEMINI_API_KEY,
});

// 3. Create in-memory vector store from chunks
const vectorStore = await MemoryVectorStore.fromDocuments(splits, embeddings);

app.get("/", (req, res) => {
  res.json({ text: "This is root" });
});

app.post("/api/chat", async (req, res) => {
  const { messages } = req.body;
  const data = messages?.at(-1) || { content: "who is you ?" };
  console.log("Post request hitting: ", data);

  // // 4. Similarity search (k = 3)
  const results = await vectorStore.similaritySearch(data?.content);

  let retrieveContext = "";
  results.forEach((doc) => {
    retrieveContext += doc.pageContent;
  });

  const Updatedmessages = [
    {
      role: "system",
      content: `This is context provided by my RAG System: ${retrieveContext}, riply to the query asked by user, from this context`,
    },
    data,
  ];

  const result = await agent.invoke({ messages: Updatedmessages });
  console.log("resuuu---->", result?.messages?.at(-1)?.content);

  res.json({ content: result?.messages?.at(-1)?.content });
});

const PORT = process.env.PORT || 8000;

app.listen(PORT, "0.0.0.0", () => {
  console.log(`Server running on port ${PORT}`);
});
