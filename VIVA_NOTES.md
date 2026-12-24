# Viva Notes — CopyCatch (Distributed Assignment Similarity Checker)

Simple answers. Pehle concept samjho, phir apne words mein bolo.

## 1. Tumhara project kis problem ko solve karta hai?
Teacher ko copied assignments pakarne ke liye har student ka kaam har
doosre student se compare karna parta hai. 50 students matlab 1,225
pairs, 200 students matlab 19,900 pairs. Ye haath se parhna mumkin
nahi, is liye copying — khaas tor par thodi si editing wali copying —
pakri nahi jati. CopyCatch saare pairs parallel compare karke flagged
pairs aur unke copied sentences evidence ke tor par dikha deta hai.

## 2. Ye PDC project kyun hai? Parallel kahan hai?
Pairs ki comparison embarrassingly parallel kaam hai: har pair ka
score doosre pair se independent hai. Server (MPI rank 0) pairs ko
chunks mein baant kar MPI workers ko bhejta hai, workers aik sath
calculate karte hain, server partial results jod kar final result
frontend ko deta hai. Frontend aur server alag processes hain, is liye
distributed client-server model bhi hai.

## 3. Similarity kaise calculate hoti hai?
Teen cheezon ka hybrid score hai: 55% word containment (chhoti
assignment ke kitne meaningful words doosri mein bhi hain), 25%
TF-IDF cosine similarity, aur 20% phrase (bigram) containment (copied
phrases). Pehle stop-words ("the", "is", "and") remove hote hain.
TF-IDF mein jo word har assignment mein hai uski weight kam, jo rare
hai uski weight zyada hoti hai.

## 4. Sirf cosine similarity kyun nahi use ki?
Research mein TF-IDF + cosine standard hai, lekin lightly edited copy
par pure cosine score kam deta hai, aur sirf word overlap honest
same-topic answers ko zyada score de deta hai. Hybrid score dono
problems ko balance karta hai. Sample class mein copied pairs 88.5%
aur 81.2% aaye, paraphrase 30.2%, aur honest pairs 19% se neeche rahe.

## 5. Threshold 25% kyun? Risk bands kya hain?
60%+ High (likely copied), 40–60% Medium, 25–40% Review (paraphrase ho
sakta hai), 25% se neeche Normal — same topic par honest answers itna
share kar sakte hain. Threshold teacher slider se change kar sakta hai.

## 6. MPI mein rank, size, ANY_SOURCE, Status kya hain?
Size total processes, rank har process ka number. Rank 0 web server
hai, baqi workers. Server ko nahi pata konsa worker pehle finish
karega, is liye `ANY_SOURCE`/`ANY_TAG` se kisi bhi worker ka result
accept karta hai, aur `MPI.Status` se pata chalta hai result kis ne
bheja. Wildcards sirf receive mein hote hain, send mein nahi.

## 7. Load balancing kahan hai?
Pairs chhote chunks mein hain. Jo worker pehle free hota hai, server
usi ko agla chunk de deta hai — dynamic load balancing. Aur profiles
(documents ka TF-IDF data) har worker ko job ke start mein aik dafa
bheje jate hain, har pair ke sath nahi, warna communication
calculation se zyada time le leti.

## 8. Speedup kitna mila? Chhoti class par slow kyun?
Speedup = sequential time ÷ parallel time. 200 assignments (19,900
pairs) par parallel sequential se tez tha, test VM par lagbhag
1.2–1.5 guna, 300 par lagbhag 1.7 guna. Chhoti class (14 students,
91 pairs) par MPI communication overhead calculation se zyada hai, is
liye wahan parallel faida nahi deta — frontend ye honestly likh kar
dikha deta hai. Ye Amdahl's law aur overhead ka practical example hai.

## 9. Kya ye cheating ka proof hai?
Nahi. Similarity evidence hai, proof nahi. Honest answers bhi words
share karte hain, aur poori tarah rewrite ki hui copy low score kar
sakti hai. Is liye CopyCatch copied sentences dikhata hai taake
teacher khud parh kar faisla kare. Final judgement human ka hai.

## 10. Turnitin se farq kya hai?
Turnitin internet aur apne database se compare karta hai aur paid hai,
student work bahar ke server par jata hai. CopyCatch class ke andar
students ko aapas mein compare karta hai (intra-corpal), free hai, aur
teacher ke apne computer par chalta hai — data bahar nahi jata.
Internet se copy pakarna iski limitation hai, future work hai.

## 11. Frontend kaise bana hai? Backend se baat kaise hoti hai?
Frontend HTML, CSS aur vanilla JavaScript hai — dashboard, drag-drop
upload, progress bar, results table, heatmap, evidence modal. Backend
Python ka HTTP server hai jo JSON API deta hai: analysis start karna,
job progress poll karna, pair evidence lena. Analysis background job
ke tor par chalti hai, is liye frontend progress dikha sakta hai aur
page freeze nahi hota.

## 12. Ghalat input ya bara data aaye to?
Validation hai: kam se kam 2 assignments, har text ki min/max length,
max 300 assignments, threshold 0–100. Ghalat input par saaf error
message aata hai, server crash nahi hota. Aik time par aik hi analysis
chalti hai, doosri request ko "already running" ka jawab milta hai.
Student names aur text frontend mein escape hote hain, is liye koi
assignment mein HTML/script likh kar page kharab nahi kar sakta.

## 13. Limitations aur future work?
Sirf text assignments hain; PDF/DOCX aur code assignments future work
hain. Internet se comparison nahi hota. Worker crash ho to job error
de deta hai, chunk dobara assign karna future work hai. Aage ja kar
semantic similarity (embeddings) add ho sakti hai taake paraphrase
bhi behtar pakra jaye, aur OpenMP se har worker ke andar threads use
karke hybrid MPI+OpenMP ban sakta hai.
