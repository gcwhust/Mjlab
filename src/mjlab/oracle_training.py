"""Asynchronous PPO rollout support.

This module deliberately keeps environment processes alive for the whole run:
only small control messages travel through Pipes while encoded state lives in
shared memory.  Each process owns several independent match threads.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import random
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import ClassVar

import numpy as np

from mjlab.actions import Action, ActionKind
from mjlab.experiments import ExperimentLayout
from mjlab.full_policy import (
    ACTION_SIZE,
    MAX_WALL_TILES,
    OBSERVATION_SIZE,
    ORACLE_WALL_PADDING,
    action_index,
    encode_oracle_compact,
    encode_public_state,
    legal_mask,
)
from mjlab.game import MatchEngine, RandomLegalPolicy
from mjlab.oracle_guiding import OracleKeepRates
from mjlab.oracle_model import make_oracle_model
from mjlab.tiles import tile_type


@dataclass(frozen=True, slots=True)
class OracleTrainingConfig:
    seed: int = 20260824
    updates: int = 10
    matches_per_update: int = 64
    workers: int = 16
    environments_per_worker: int = 2
    rounds_per_match: int = 8
    freeze_policy_per_rollout: bool = True
    historical_checkpoint: str | None = None
    mixed_league_probability: float = 0.5
    epochs: int = 2
    minibatch_size: int = 4096
    hidden_size: int = 256
    learning_rate: float = 3e-4
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    reward_scale: float = 20.0
    gamma: float = 0.995
    gae_lambda: float = 0.95
    max_batch_size: int = 512
    batch_wait_ms: float = 3.0
    device: str = "cuda:0"
    oracle_schedule: bool = False
    wall_encoder: str = "gru"
    training_fast: bool = True
    checkpoint_every: int = 5
    max_training_hours: float | None = None

    def __post_init__(self) -> None:
        if self.environments_per_worker not in (1, 2, 3, 4):
            raise ValueError("environments_per_worker must be between 1 and 4")
        if self.rounds_per_match <= 0:
            raise ValueError("rounds_per_match must be positive")
        if self.wall_encoder not in {"gru", "conv"}:
            raise ValueError("wall_encoder must be 'gru' or 'conv'")
        if self.max_training_hours is not None and self.max_training_hours <= 0:
            raise ValueError("max_training_hours must be positive")
        if not 0 <= self.mixed_league_probability <= 1:
            raise ValueError("mixed_league_probability must be in [0, 1]")


@dataclass(slots=True)
class Transition:
    public: np.ndarray; opponents: np.ndarray; wall_counts: np.ndarray; wall_order: np.ndarray
    presence: np.ndarray; mask: np.ndarray; action: int; old_log_prob: float; old_value: float
    match: tuple[int, int]; seat: int; round_index: int; reward: float = 0.0; done: bool = False


def oracle_rates(update: int, total_updates: int, schedule: bool) -> OracleKeepRates:
    if not schedule: return OracleKeepRates(1.0, 1.0, 1.0)
    p = update / max(total_updates, 1)
    if p <= .4: return OracleKeepRates(1., 1., 1.)
    if p <= .55: return OracleKeepRates(1., 1., 1. - (p-.4)/.15)
    if p <= .7: return OracleKeepRates(1., 1. - (p-.55)/.15, 0.)
    if p <= .9: return OracleKeepRates(1. - (p-.7)/.2, 0., 0.)
    return OracleKeepRates(0., 0., 0.)


class _SharedSlots:
    SPECS: ClassVar = {"public": ((OBSERVATION_SIZE,), np.float32), "opponents": ((3, 27), np.uint8), "wall_counts": ((27,), np.uint8), "wall_order": ((MAX_WALL_TILES,), np.uint8), "mask": ((ACTION_SIZE,), np.bool_)}
    def __init__(self, slots: int, *, names: dict[str, str] | None = None) -> None:
        self.slots=slots; self.blocks={}; self.arrays={}
        for key, (tail, dtype) in self.SPECS.items():
            shape=(slots,*tail); size=int(np.prod(shape))*np.dtype(dtype).itemsize
            block=shared_memory.SharedMemory(create=names is None, name=None if names is None else names[key], size=size)
            self.blocks[key]=block; self.arrays[key]=np.ndarray(shape, dtype=dtype, buffer=block.buf)
    @property
    def names(self): return {key: block.name for key, block in self.blocks.items()}
    def close(self, unlink=False):
        for block in self.blocks.values():
            block.close()
            if unlink: block.unlink()


class _SlotPolicy(RandomLegalPolicy):
    def __init__(self, slot, match_id, learner_seats, conn, slots, response, send_lock): self.slot,self.match_id,self.learner_seats,self.conn,self.slots,self.response,self.send_lock=slot,match_id,frozenset(learner_seats),conn,slots,response,send_lock
    def _choose(self, state, seat, actions, decision_type):
        o,c,w=encode_oracle_compact(state,seat); self.slots.arrays["public"][self.slot]=encode_public_state(state,seat); self.slots.arrays["opponents"][self.slot]=o; self.slots.arrays["wall_counts"][self.slot]=c; self.slots.arrays["wall_order"][self.slot]=w; self.slots.arrays["mask"][self.slot]=legal_mask(actions)
        with self.send_lock: self.conn.send(("decision",self.slot,self.match_id,seat,decision_type,state.match_round_index,seat in self.learner_seats))
        chosen=self.response.get(); return next(a for a in actions if action_index(a)==chosen)
    def choose_discard(self,state,seat,rng):
        del rng; return self._choose(state,seat,tuple(Action(ActionKind.DISCARD,t) for t in sorted({tile_type(v) for v in state.hands[seat]})),"discard")
    def choose_claim(self,state,seat,actions,rng): del rng; return self._choose(state,seat,actions,"claim")
    def choose_self_action(self,state,seat,actions,rng):
        del rng; choices=tuple(a for a in actions if a.kind is not ActionKind.DISCARD)
        if not choices: return None
        action=self._choose(state,seat,(*choices,Action(ActionKind.PASS)),"self_action"); return None if action.kind is ActionKind.PASS else action
    def choose_haidi(self,state,seat,rng): del rng; return self._choose(state,seat,(Action(ActionKind.TAKE_HAIDI),Action(ActionKind.PASS_HAIDI)),"haidi")


def _worker(conn: Connection, worker_id: int, envs: int, slots_count: int, names: dict[str,str], fast: bool, rounds_per_match: int) -> None:
    slots=_SharedSlots(slots_count,names=names); responses=[queue.Queue() for _ in range(envs)]; lock=threading.Lock(); ids=[-1]*envs
    def start(local,seed,match_id,learner_seats):
        ids[local]=match_id; slot=worker_id*envs+local
        def run():
            try:
                result=MatchEngine(seed,rounds=rounds_per_match,record_events=not fast).play(_SlotPolicy(slot,match_id,learner_seats,conn,slots,responses[local],lock))
                with lock: conn.send(("done",slot,match_id,result.scores,[x.scores for x in result.rounds]))
            except Exception:  # noqa: BLE001 - worker errors must reach the coordinator
                with lock: conn.send(("error",traceback.format_exc()))
        threading.Thread(target=run,daemon=True).start()
    try:
        while True:
            command=conn.recv()
            if command[0]=="start": start(*command[1:])
            elif command[0]=="action" and ids[command[1]]==command[2]: responses[command[1]].put(command[3])
            elif command[0]=="stop": return
    finally: slots.close(); conn.close()


class _AsyncPool:
    def __init__(self, config):
        self.config=config; self.slots=_SharedSlots(config.workers*config.environments_per_worker); self.parents=[]; self.processes=[]; self.next_seed=0; self.next_match=0; self.rng=random.Random(config.seed + 73); context=mp.get_context("spawn")
        for wid in range(config.workers):
            parent,child=context.Pipe(); process=context.Process(target=_worker,args=(child,wid,config.environments_per_worker,self.slots.slots,self.slots.names,config.training_fast,config.rounds_per_match)); process.start(); child.close(); self.parents.append(parent); self.processes.append(process)
        self.start_all()
    def start(self,parent,local):
        self.next_seed+=1; self.next_match+=1
        learner_seats=(0,1,2,3)
        if self.config.historical_checkpoint and self.rng.random() < self.config.mixed_league_probability:
            learner_seats=tuple(sorted(self.rng.sample(range(4), 2)))
        parent.send(("start",local,self.config.seed+self.next_seed,self.next_match,learner_seats))
    def start_all(self):
        """Start exactly one fresh match in every slot under the next policy snapshot."""
        for parent in self.parents:
            for local in range(self.config.environments_per_worker): self.start(parent,local)
    def close(self):
        for p in self.parents:
            try:p.send(("stop",))
            except (BrokenPipeError,EOFError):pass
            p.close()
        for process in self.processes:
            process.join(5)
            if process.is_alive(): process.terminate(); process.join()
        self.slots.close(unlink=True)


def _mask(o,c,w,rates,rng):
    p=np.asarray([rng.random()<rates.opponent_hands,rng.random()<rates.wall_counts,rng.random()<rates.wall_order],dtype=np.float32)
    return (o.copy() if p[0] else np.zeros_like(o), c.copy() if p[1] else np.zeros_like(c), w.copy() if p[2] else np.full_like(w,ORACLE_WALL_PADDING),p)


def compute_gae(rows: list[Transition], gamma=.995, gae_lambda=.95):
    advantages=np.zeros(len(rows),np.float32); returns=np.zeros(len(rows),np.float32); groups={}
    for i,row in enumerate(rows): groups.setdefault((row.match,row.seat),[]).append(i)
    for indices in groups.values():
        gae=0.
        for pos in range(len(indices)-1,-1,-1):
            i=indices[pos]; row=rows[i]; next_value=0. if row.done or pos+1==len(indices) else rows[indices[pos+1]].old_value
            gae=row.reward+gamma*next_value*(not row.done)-row.old_value+gamma*gae_lambda*(not row.done)*gae; advantages[i]=gae; returns[i]=gae+row.old_value
    return advantages,returns


class _PinnedDoubleBuffer:
    """Two pinned host buffers per tensor layout avoid blocking H2D copies."""
    def __init__(self): self.buffers={}; self.next={}
    def stage(self, torch, array):
        # This function is called while inference_mode is active.  Pinned host
        # buffers must remain normal mutable tensors because the next batch
        # overwrites them during PPO training.
        with torch.inference_mode(False):
            key=(array.shape, array.dtype.str)
            buffers=self.buffers.get(key)
            if buffers is None:
                buffers=[torch.empty(array.shape,dtype=torch.from_numpy(array).dtype,pin_memory=True) for _ in range(2)]
                self.buffers[key]=buffers; self.next[key]=0
            index=self.next[key]; self.next[key]=1-index; buffers[index].copy_(torch.from_numpy(array)); return buffers[index]


_PINNED_DOUBLE_BUFFER = _PinnedDoubleBuffer()


def _tensor(torch,array,device,pin):
    value=_PINNED_DOUBLE_BUFFER.stage(torch,array) if pin else torch.from_numpy(array)
    return value.to(device,non_blocking=pin)


def train_oracle(config: OracleTrainingConfig, layout: ExperimentLayout, *, resume_checkpoint: Path | None = None) -> Path:
    import torch
    from torch import nn
    from torch.distributions import Categorical
    from torch.utils.tensorboard import SummaryWriter
    if config.device.startswith("cuda") and not torch.cuda.is_available(): raise RuntimeError("CUDA training requested but unavailable in gcw_mjlab")
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed); device=torch.device(config.device); amp=device.type=="cuda"; model=make_oracle_model(config.hidden_size,device,wall_encoder=config.wall_encoder); optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate); first=1
    if resume_checkpoint:
        saved=torch.load(resume_checkpoint,map_location=device,weights_only=False); model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); first=int(saved["update"])+1
    opponent_model=None
    if config.historical_checkpoint:
        historical=torch.load(config.historical_checkpoint,map_location=device,weights_only=False)
        historical_config=historical["config"]
        if int(historical_config["hidden_size"]) != config.hidden_size:
            raise ValueError("historical checkpoint hidden size differs from learner")
        opponent_model=make_oracle_model(config.hidden_size,device,wall_encoder=historical_config.get("wall_encoder","gru"))
        opponent_model.load_state_dict(historical["model"])
        opponent_model.eval()
    writer=SummaryWriter(layout.logs); (layout.root/"training-config.json").write_text(json.dumps(asdict(config),indent=2),encoding="utf-8"); pool=_AsyncPool(config); started=time.monotonic(); pending={}; rng=random.Random(config.seed+991)
    try:
      for update in range(first,config.updates+1):
        model.eval(); rates=oracle_rates(update,config.updates,config.oracle_schedule); rows=[]; scores=[]; rounds=0; batches=[]; t0=time.monotonic()
        # Frozen-rollout PPO: every live environment plays exactly one match
        # with the same parameters.  No replacement match is started until the
        # optimizer has consumed the whole batch.
        target_matches=(config.workers*config.environments_per_worker if config.freeze_policy_per_rollout else config.matches_per_update)
        while len(scores)<target_matches:
            decisions=[]; ready=wait(pool.parents); deadline=time.monotonic()+config.batch_wait_ms/1000
            while not decisions and time.monotonic()<deadline:
                for parent in ready:
                    while parent.poll():
                        message=parent.recv()
                        if message[0]=="error": raise RuntimeError(message[1])
                        if message[0]=="done":
                            _,slot,match_id,final,round_scores=message
                            match=(slot,match_id)
                            finished=pending.pop(match,[])
                            # Score each round exactly once: credit is attached to that seat's final
                            # decision in the round, then GAE propagates it over preceding decisions.
                            for seat in range(4):
                                seat_rows=[x for x in finished if x.seat==seat]
                                for round_index,delta in enumerate(round_scores):
                                    bucket=[x for x in seat_rows if x.round_index==round_index]
                                    if bucket: bucket[-1].reward+=float(delta[seat])/config.reward_scale
                                if seat_rows: seat_rows[-1].done=True
                            rows.extend(finished); scores.append(final); rounds+=len(round_scores)
                            if not config.freeze_policy_per_rollout:
                                pool.start(parent,slot%config.environments_per_worker)
                        elif message[0]=="decision": decisions.append((parent,message))
                if not decisions: ready=wait(pool.parents,timeout=max(0,deadline-time.monotonic()))
            if not decisions: continue
            public=[]; opp=[]; counts=[]; order=[]; masks=[]; presence=[]
            for _,message in decisions:
                slot=message[1]; o,c,w,p=_mask(pool.slots.arrays["opponents"][slot],pool.slots.arrays["wall_counts"][slot],pool.slots.arrays["wall_order"][slot],rates,rng); public.append(pool.slots.arrays["public"][slot].copy());opp.append(o);counts.append(c);order.append(w);masks.append(pool.slots.arrays["mask"][slot].copy());presence.append(p)
            public_t=_tensor(torch,np.stack(public),device,amp); opp_t=_tensor(torch,np.stack(opp),device,amp); counts_t=_tensor(torch,np.stack(counts),device,amp); order_t=_tensor(torch,np.stack(order),device,amp); presence_t=_tensor(torch,np.stack(presence),device,amp); legal=_tensor(torch,np.stack(masks),device,amp)
            learner_indices=[index for index,(_,message) in enumerate(decisions) if message[6]]
            opponent_indices=[index for index,(_,message) in enumerate(decisions) if not message[6]]
            chosen=np.zeros(len(decisions),dtype=np.int64); behavior_logp=np.zeros(len(decisions),dtype=np.float32); behavior_values=np.zeros(len(decisions),dtype=np.float32)
            for indices_for_model, behavior_model, record_value in ((learner_indices,model,True),(opponent_indices,opponent_model,False)):
                if not indices_for_model:
                    continue
                if behavior_model is None:
                    raise RuntimeError("mixed league requested an opponent checkpoint")
                selected=torch.as_tensor(indices_for_model,device=device)
                with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp): logits,values=behavior_model(public_t[selected],opp_t[selected],counts_t[selected],order_t[selected],presence_t[selected])
                dist=Categorical(logits=logits.float().masked_fill(~legal[selected],-1e9)); sampled=dist.sample(); chosen[indices_for_model]=sampled.cpu().numpy(); behavior_logp[indices_for_model]=dist.log_prob(sampled).cpu().numpy();
                if record_value: behavior_values[indices_for_model]=values.float().cpu().numpy()
            batches.append(len(decisions))
            for i,(parent,message) in enumerate(decisions):
                _,slot,match_id,seat,_,round_index,is_learner=message
                match=(slot,match_id)
                if is_learner:
                    row=Transition(public[i],opp[i],counts[i],order[i],presence[i],masks[i],int(chosen[i]),float(behavior_logp[i]),float(behavior_values[i]),match,seat,round_index)
                    pending.setdefault(match,[]).append(row)
                parent.send(("action",slot%config.environments_per_worker,match_id,int(chosen[i])))
        elapsed=time.monotonic()-t0; advantages,returns=compute_gae(rows,config.gamma,config.gae_lambda); advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        public=_tensor(torch,np.stack([x.public for x in rows]),device,amp);opp=_tensor(torch,np.stack([x.opponents for x in rows]),device,amp);counts=_tensor(torch,np.stack([x.wall_counts for x in rows]),device,amp);order=_tensor(torch,np.stack([x.wall_order for x in rows]),device,amp);presence=_tensor(torch,np.stack([x.presence for x in rows]),device,amp);masks=_tensor(torch,np.stack([x.mask for x in rows]),device,amp);actions=torch.tensor([x.action for x in rows],device=device);old=torch.tensor([x.old_log_prob for x in rows],device=device);adv=torch.from_numpy(advantages).to(device);ret=torch.from_numpy(returns).to(device);indices=np.arange(len(rows));model.train()
        for _ in range(config.epochs):
          np.random.shuffle(indices)
          for start in range(0,len(indices),config.minibatch_size):
            selected=torch.as_tensor(indices[start:start+config.minibatch_size],device=device)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=amp): logits,values=model(public[selected],opp[selected],counts[selected],order[selected],presence[selected])
            dist=Categorical(logits=logits.float().masked_fill(~masks[selected],-1e9)); logp=dist.log_prob(actions[selected]); ratio=(logp-old[selected]).exp(); clipped=ratio.clamp(1-config.clip_ratio,1+config.clip_ratio); policy_loss=-torch.minimum(ratio*adv[selected],clipped*adv[selected]).mean(); value_loss=nn.functional.mse_loss(values.float(),ret[selected]); entropy=dist.entropy().mean(); loss=policy_loss+config.value_coefficient*value_loss-config.entropy_coefficient*entropy; optimizer.zero_grad(set_to_none=True); loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        score=np.asarray(scores,np.float32); writer.add_scalar("loss/policy",policy_loss.item(),update);writer.add_scalar("loss/value",value_loss.item(),update);writer.add_scalar("policy/entropy",entropy.item(),update);writer.add_scalar("rollout/decisions",len(rows),update);writer.add_scalar("rollout/rounds_per_second",rounds/elapsed,update);writer.add_scalar("rollout/mean_inference_batch",float(np.mean(batches)),update);writer.add_scalar("score/mean_absolute",float(np.abs(score).mean()),update);writer.add_scalar("rollout/persistent_environments",config.workers*config.environments_per_worker,update)
        checkpoint={"format":"mjlab-oracle-ppo-v2","model":model.state_dict(),"optimizer":optimizer.state_dict(),"config":asdict(config),"update":update,"oracle_keep_rates":asdict(rates),"elapsed_seconds":time.monotonic()-started};torch.save(checkpoint,layout.checkpoints/"latest.pt")
        if update%config.checkpoint_every==0 or update==config.updates:torch.save(checkpoint,layout.checkpoints/f"update-{update:06d}.pt")
        print(f"update={update:04d} matches={len(scores)} decisions={len(rows)} rounds/s={rounds/elapsed:.2f} batch={np.mean(batches):.1f} policy={policy_loss.item():.4f} value={value_loss.item():.4f} entropy={entropy.item():.4f}",flush=True)
        if config.freeze_policy_per_rollout and update < config.updates:
            pool.start_all()
        if config.max_training_hours and time.monotonic()-started>=config.max_training_hours*3600:break
    finally: pool.close();writer.close()
    return layout.checkpoints/"latest.pt"
