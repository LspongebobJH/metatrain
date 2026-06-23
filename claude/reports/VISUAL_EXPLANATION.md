# Visual Explanation: Force MAE Drop at Epoch Boundaries

## The Problem Visualized

```
Training Progress with ASE DB Dataloader:

Epoch 0:                                    Epoch 1:
┌─────────────────────────────────────┐    ┌─────────────────────────────────────┐
│ Batch order (seed=0):               │    │ Batch order (seed=1):               │
│ [B3, B7, B1, B5, B2, B4, B6]        │    │ [B2, B4, B1, B7, B3, B5, B6]        │
│                                     │    │                                     │
│ Last batch: B6                      │    │ First batch: B2                     │
│ - Large systems (50-100 atoms)      │    │ - Small systems (10-20 atoms)       │
│ - High force magnitudes             │    │ - Low force magnitudes              │
│ - Force MAE: ~0.08 eV/Å             │    │ - Force MAE: ~0.04 eV/Å  ← "DROP"  │
└─────────────────────────────────────┘    └─────────────────────────────────────┘
                    │                                      │
                    │ set_epoch(1) called here            │
                    ↓                                      ↓
            Workers KILLED                        Workers RESPAWNED
         (DB connections closed)              (New DB connections)
```

## What Happens at Epoch Boundary

```
Timeline:
─────────────────────────────────────────────────────────────────────────
Step N:     Worker 0:        Worker 1:        Worker 2:
            [Batch B6]       [Batch B4]       [Idle]
            MAE: 0.08        MAE: 0.09

─────────────────────────────────────────────────────────────────────────
Epoch End:  Worker 0: KILL   Worker 1: KILL   Worker 2: KILL
            Close DB conn.   Close DB conn.   Close DB conn.

set_epoch(1) → Reshuffle batch order with new seed

─────────────────────────────────────────────────────────────────────────
Epoch Start: Worker 0: SPAWN  Worker 1: SPAWN  Worker 2: SPAWN
             Open new DB      Open new DB      Open new DB
             
Step N+1:    Worker 0:        Worker 1:        Worker 2:
             [Batch B2]       [Batch B4]       [Batch B1]
             MAE: 0.04  ←     MAE: 0.06        MAE: 0.05
                "Drop"
─────────────────────────────────────────────────────────────────────────
```

## Force MAE Curve (Before Fix)

```
Force MAE over training steps:

0.10 │                               
     │     ╱╲                    ╱╲  
0.09 │    ╱  ╲      ╱╲    ╱╲   ╱  ╲ 
     │   ╱    ╲    ╱  ╲  ╱  ╲ ╱    ╲
0.08 │  ╱      ╲  ╱    ╲╱    ╲      ╲
     │ ╱        ╲╱              ╲    
0.07 │╱                          ╲   
     │                            ╲  
0.06 │                             ╲ 
     │                              ╲
0.05 │                               ╲
     │                                
0.04 │                                ╲
     │                                 
0.03 │                                 
     └────────────────────────────────────────
     0        500       1000      1500     2000
                        Steps
                        
     ^                  ^                  ^
  Epoch 0           Epoch 1            Epoch 2
  Start             Start              Start
                    
  Note the "drops" at epoch boundaries →  These are NOT
  performance improvements, just batch order changes!
```

## Why Different Batches Have Different MAE

```
Batch B6 (Large systems):                Batch B2 (Small systems):
┌────────────────────────────┐          ┌────────────────────────────┐
│ Structure 1: 87 atoms      │          │ Structure 1: 12 atoms      │
│   Max force: 2.3 eV/Å      │          │   Max force: 0.4 eV/Å      │
│   Avg force: 0.8 eV/Å      │          │   Avg force: 0.2 eV/Å      │
│                            │          │                            │
│ Structure 2: 104 atoms     │          │ Structure 2: 18 atoms      │
│   Max force: 3.1 eV/Å      │          │   Max force: 0.6 eV/Å      │
│   Avg force: 1.2 eV/Å      │          │   Avg force: 0.3 eV/Å      │
│                            │          │                            │
│ Batch MAE: ~0.08 eV/Å      │          │ Batch MAE: ~0.04 eV/Å      │
│  (harder to predict)       │          │  (easier to predict)       │
└────────────────────────────┘          └────────────────────────────┘
```

## The Fix: persistent_workers=True

```
With persistent_workers=False (BEFORE):
─────────────────────────────────────────────────────────────────
Epoch 0:  [Spawn Workers] → Train → [Kill Workers]
                                          │
                        Epoch boundary    │ DB connections lost
                                          │ Worker state lost
                                          ↓
Epoch 1:  [Spawn Workers] → Train → [Kill Workers]
             ↑ New DB connections
             ↑ Fresh worker processes
─────────────────────────────────────────────────────────────────

With persistent_workers=True (AFTER):
─────────────────────────────────────────────────────────────────
Epoch 0:  [Spawn Workers] → Train → [Workers kept alive]
                                          │
                        Epoch boundary    │ DB connections maintained
                                          │ Worker state preserved
                                          ↓
Epoch 1:  [Reuse Workers] → Train → [Workers kept alive]
             ↑ Same DB connections
             ↑ Same worker processes
─────────────────────────────────────────────────────────────────
```

## Impact of Fix

```
┌──────────────────────────────────────────────────────────────────┐
│ Before Fix:                                                      │
│ - Workers killed/respawned at epoch boundaries                   │
│ - DB connections reopened                                        │
│ - Potential cache staleness                                      │
│ - Connection overhead                                            │
│ - MAE discontinuity amplified                                    │
└──────────────────────────────────────────────────────────────────┘
                              ↓
                        Apply Fix
                              ↓
┌──────────────────────────────────────────────────────────────────┐
│ After Fix:                                                       │
│ - Workers persist across epochs                                  │
│ - DB connections maintained                                      │
│ - No cache staleness                                             │
│ - No connection overhead                                         │
│ - MAE discontinuity reduced (but still exists due to batch       │
│   order changes, which is intentional)                           │
└──────────────────────────────────────────────────────────────────┘
```

## Expected Behavior After Fix

The MAE will **still change** at epoch boundaries because:
1. Batch order changes (intentional for training diversity)
2. Different structures have different force magnitudes

But the changes will be **smoother** because:
1. No worker restart overhead
2. No DB connection churn
3. More consistent data loading behavior

```
Force MAE curve (AFTER fix - expected):

0.08 │                               
     │    ╱╲      ╱╲      ╱╲    
0.07 │   ╱  ╲    ╱  ╲    ╱  ╲   
     │  ╱    ╲  ╱    ╲  ╱    ╲  
0.06 │ ╱      ╲╱      ╲╱      ╲ 
     │╱                         ╲
0.05 │                           ╲
     │                            ╲
0.04 │                             ╲
     │                              ╲
0.03 │                               ╲
     └────────────────────────────────────
     0        500       1000      1500  
                    Steps
     
     Note: Variations still exist at epoch boundaries,
     but they're smaller and more consistent
```

## Key Takeaway

**The "drop" is not a bug, it's expected behavior from batch reordering.**

What we fixed:
- ✅ Worker/connection churn
- ✅ Cache staleness
- ✅ Initialization overhead

What we didn't "fix" (because it's intentional):
- ❌ Batch order changes between epochs (needed for training diversity)
- ❌ MAE variations from different data distributions

The fix makes the discontinuity **smaller and more predictable**, but doesn't eliminate it entirely (nor should it).
