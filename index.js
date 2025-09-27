import dotenv from 'dotenv';
dotenv.config();


//LOAD PDF
import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';


async function indexDocument(){
const PDF_PATH = './Dsa.pdf';
const pdfLoader = new PDFLoader(PDF_PATH); 
const rawDocs = await pdfLoader.load();

console.log("PDF LOADED");
//chunking


const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
const chunkedDocs = await textSplitter.splitDocuments(rawDocs);

console.log("CHUNKING COMPLETED");
//vector emeeding model



const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
  });
  console.log("Embedding model configured");

// database configure

//initlize pine cone


const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

console.log("PINECONE CONFIGURED")
//langchain (chunking,embedde,database)


await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });

console.log("DATA STORED")

}

indexDocument();


