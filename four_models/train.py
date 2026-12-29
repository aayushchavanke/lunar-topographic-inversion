"""Train one or all four models from reviewed manifest labels."""
import argparse,random
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,classification_report
from dataset import LunarManifestDataset
from models import build_model

def seed_everything(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def run_epoch(model,loader,optimizer,criterion,device,scaler=None,train=False):
 model.train(train);losses=[];ys=[];preds=[];probs=[]
 for b in loader:
  image=b["image"].to(device);label=b["label"].to(device)
  dem=b.get("dem");solar=b.get("solar")
  dem=dem.to(device) if dem is not None else None
  solar=solar.to(device) if solar is not None else None
  if train:optimizer.zero_grad(set_to_none=True)
  with torch.set_grad_enabled(train):
   with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=(device.type=="cuda" and scaler is not None)):
    logits=model(image=image,dem=dem,solar=solar);loss=criterion(logits,label)
   if train:scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
  losses.append(loss.item());ys.extend(label.cpu().tolist());preds.extend(logits.argmax(1).cpu().tolist())
  probs.extend(torch.softmax(logits,1).detach().cpu().numpy().tolist())
 return {"loss":float(np.mean(losses)),"accuracy":accuracy_score(ys,preds),
  "balanced_accuracy":balanced_accuracy_score(ys,preds),
  "macro_f1":f1_score(ys,preds,average="macro",zero_division=0),
  "confusion_matrix":confusion_matrix(ys,preds,labels=[0,1]).tolist(),
  "report":classification_report(ys,preds,labels=[0,1],zero_division=0),
  "targets":ys,"predictions":preds,"probabilities":probs}

def main():
 p=argparse.ArgumentParser();p.add_argument("--config",default="four_models/config.yaml")
 p.add_argument("--model",choices=["all","optical","dem","fusion","solar_fusion"],default="all");a=p.parse_args()
 cfg=yaml.safe_load(Path(a.config).read_text());seed_everything(cfg["training"]["seed"])
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
 d,t,m=cfg["data"],cfg["training"],cfg["model"];names=["optical","dem","fusion","solar_fusion"] if a.model=="all" else [a.model]
 out=Path(cfg["output_dir"]);out.mkdir(parents=True,exist_ok=True)
 for name in names:
  needs_dem=name!="optical";needs_solar=name=="solar_fusion"
  tr=LunarManifestDataset(d["train_csv"],d["image_size"],needs_dem,needs_solar)
  va=LunarManifestDataset(d["val_csv"],d["image_size"],needs_dem,needs_solar)
  if set(tr.frame.label.unique())!={0,1}:print(f"WARNING: {name} train split does not contain both classes.")
  if set(va.frame.label.unique())!={0,1}:raise ValueError("Validation split must contain both reviewed classes.")
  tl=DataLoader(tr,batch_size=d["batch_size"],shuffle=True,num_workers=d["num_workers"],pin_memory=device.type=="cuda")
  vl=DataLoader(va,batch_size=d["batch_size"],shuffle=False,num_workers=d["num_workers"],pin_memory=device.type=="cuda")
  model=build_model(name,pretrained=m["pretrained"],num_classes=2).to(device)
  opt=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=t["epochs"])
  criterion=nn.CrossEntropyLoss();scaler=torch.amp.GradScaler("cuda",enabled=(device.type=="cuda" and t["amp"]))
  best=-1;stale=0;hist=[];md=out/name;md.mkdir(parents=True,exist_ok=True)
  for epoch in range(t["epochs"]):
   trm=run_epoch(model,tl,opt,criterion,device,scaler,True)
   vam=run_epoch(model,vl,None,criterion,device,None,False);sched.step()
   hist.append({"epoch":epoch+1,"train_loss":trm["loss"],"val_loss":vam["loss"],
                "val_balanced_accuracy":vam["balanced_accuracy"],"val_macro_f1":vam["macro_f1"]})
   print(f"{name} {epoch+1}/{t['epochs']} train={trm['loss']:.4f} val_BA={vam['balanced_accuracy']:.4f}")
   if vam["balanced_accuracy"]>best:
    best=vam["balanced_accuracy"];stale=0
    torch.save({"model_name":name,"model_state_dict":model.state_dict(),"config":cfg,"best_val":vam},md/"best.pt")
   else:
    stale+=1
    if stale>=t["patience"]:break
  pd.DataFrame(hist).to_csv(md/"history.csv",index=False)
  if d.get("test_csv"):
   te=LunarManifestDataset(d["test_csv"],d["image_size"],needs_dem,needs_solar)
   el=DataLoader(te,batch_size=d["batch_size"],shuffle=False,num_workers=d["num_workers"])
   ck=torch.load(md/"best.pt",map_location=device);model.load_state_dict(ck["model_state_dict"])
   res=run_epoch(model,el,None,criterion,device,None,False)
   (md/"test_metrics.txt").write_text(f"BA: {res['balanced_accuracy']:.4f}\nMacro-F1: {res['macro_f1']:.4f}\nAccuracy: {res['accuracy']:.4f}\nConfusion: {res['confusion_matrix']}\n\n{res['report']}")
   pd.DataFrame({"target":res["targets"],"prediction":res["predictions"],
                 "p_crater":np.array(res["probabilities"])[:,0],
                 "p_mound":np.array(res["probabilities"])[:,1]}).to_csv(md/"test_predictions.csv",index=False)
if __name__=="__main__":main()
