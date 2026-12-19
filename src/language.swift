import NaturalLanguage
import Foundation
let reco = NLLanguageRecognizer()
while let line=readLine(){
 let x=try! JSONSerialization.jsonObject(with:Data(line.utf8)) as! [String:Any]
 let t=x["text"] as! String
 reco.reset()
 reco.processString(t)
 let l=reco.dominantLanguage?.rawValue ?? "unknown"
 print(x["chunk_id"]!,l,reco.languageHypotheses(withMaximum:1).values.first ?? 0,separator:"\t")
}
