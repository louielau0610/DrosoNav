"""Bounded real-data pilot with animal-grouped, nested predictive comparisons."""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .ephys_prefix import AUTHOR_RECORDS
from .fetch_ephys import VERSION

TAUS = [.02,.05,.10,.20,.40]
DELAYS = [0.,.05,.10,.15,.20]
RIDGES = [.01,.1,1.]
GRIDS = [(tf,ts,delay) for tf in TAUS for ts in TAUS if tf < ts for delay in DELAYS]
MODELS = ["static", "shape_constrained", "generic_two_pole"]


def protocol():
    return dict(version=VERSION, records=AUTHOR_RECORDS, prefix_s=120, calibration_s=20,
                sample_rate_hz=100, target="yaw degrees/s; source factor .000395/.000436",
                spike_processing="Wilson Lab source normalization and fixed thresholds: a1=5.75, a2=15; height=2.5, prominence window=10s",
                firing_rate="source 12.5ms bins, symmetric 25ms Gaussian, cubic interpolation; offline association only",
                ball_smoothing="Gaussian sigma=10ms replaces source GP smoothing; partial reproduction",
                mask="all activity levels; stimulus >=2.5V and +/-2.5s excluded; recording edges +/-1s",
                calibration="input and target means from first20s eligible baseline; evaluation begins at20s, no heldout dynamic fit",
                comparison="static per-type gains; constrained a1=Hs, a2=Hf-Hs; generic per-type independent Hf/Hs weights",
                shared_temporal_grid=dict(taus_s=TAUS,delays_s=DELAYS,ridge=RIDGES,candidates_per_dynamic_model=len(GRIDS)*len(RIDGES)),
                degrees_of_freedom="same two pole locations and delay grid; each observed type uses the same fast/slow basis; constrained has2 readout gains, generic4; each has intercept; expanded basis caches are not biological cells",
                validation="leave one recording/animal out, inner leave one remaining animal out chooses grid/ridge; per-animal normalized MSE",
                objective="MSE / MSE of heldout animal's first20s calibration-mean predictor; equal animal weights",
                statistics="paired animal bootstrap5000 seed3035; exploratory95% intervals, no confirmatory biological necessity claim",
                diagnostic_kernel="exact author filter function on first20% of concatenated no-stim prefix, 4s window,12.5Hz cutoff,7.5Hz DPSS; physical lag=source lag+one sample, calibrated with known synthetic delays",
                limitations=["fixed-prefix pilot, not full-paper replication", "fixed spike thresholds have no manual ground truth",
                             "only3 simultaneous a1/a2 animals", "missing contralateral/unrecorded inputs remain missing",
                             "observational prediction does not identify causation or the engineering error-to-action law",
                             "symmetric firing-rate smoothing prevents a real-time/causal prediction claim"],
                stop="one fixed preprocessing/model recipe; retain negatives, no new controller training or independent closed-loop test")


def normalized_voltage(voltage, fs):
    """Transcribed fixed source semantics, including its fs-by-seconds reshape.

    Adapted from Wilson Lab spike_tools.py; MIT notice in author_reference/LICENSE.
    Prefix processing differs from processing the original complete recording.
    """
    detrended = np.zeros_like(voltage)
    for timescale in [120,30]:
        detrended += signal.detrend(voltage,bp=np.arange(0,len(voltage)-1,timescale*fs))/2
    order, wn = signal.buttord(wp=100,ws=.05,gpass=3,gstop=30,fs=fs)
    b,a = signal.butter(order,wn,btype="high",fs=fs)
    high = signal.filtfilt(b,a,detrended)
    matrices = [np.roll(high,shift).reshape(fs,-1) for shift in [-fs//2,0,fs//2]]
    medians = [np.median(matrix,axis=0) for matrix in matrices]
    mads = [np.median(np.abs(matrix-median),axis=0)*1.4826 for matrix,median in zip(matrices,medians)]
    median = signal.resample(np.mean(medians,axis=0),len(voltage))
    mad = signal.resample(np.mean(mads,axis=0),len(voltage))
    return (high-median)/mad


def firing_rate(voltage, fs, neuron_type, time_ephys, time_ball):
    processed = normalized_voltage(voltage,fs)
    peaks,_ = signal.find_peaks(processed,height=2.5,wlen=10*fs,prominence=5.75 if neuron_type=="a1" else 15.)
    spikes = np.zeros(len(voltage),dtype=np.uint8)
    spikes[peaks] = 1
    samples = int(.0125*fs)
    bins = spikes.reshape(-1,samples).sum(axis=1)
    bin_times = np.arange(len(bins))*samples/fs
    tau = np.arange(-5*.025,5*.025,samples/fs)
    kernel = np.exp(-.5*(tau/.025)**2)
    kernel /= kernel.sum()
    full = signal.convolve(kernel,bins,mode="full",method="direct")
    middle = int(np.round(len(kernel)/2))
    rates = full[middle:middle+len(bins)]/(samples/fs)
    native = interp1d(bin_times,rates,kind="cubic",fill_value="extrapolate")(time_ephys)
    native = np.maximum(native,0)
    native = signal.convolve(native,np.ones(3)/3,mode="same",method="direct")
    sampled = np.interp(time_ball,time_ephys,native)
    refractory = float(np.mean(np.diff(peaks)/fs < .001)) if len(peaks)>1 else 0.
    return sampled,peaks,dict(spikes=int(len(peaks)),rate_hz=float(len(peaks)/(len(voltage)/fs)),
                              isi_under_1ms_fraction=refractory)


def preprocess(prefix, out):
    processed, qc, source_records = {}, [], []
    (out/"processed").mkdir()
    (out/"spike_qc").mkdir()
    for record, labels in AUTHOR_RECORDS.items():
        manifest = json.loads((prefix/(record+".json")).read_text(encoding="utf-8"))
        with np.load(prefix/(record+".npz")) as source:
            fs = int(source["ephys_SR"])
            t_ephys = source["t_ephys"]
            t = source["t_ball"]
            if not np.isclose(float(source["ball_SR"]),100):
                raise ValueError("Pilot recipe is fixed to source 100Hz ball traces")
            yaw = gaussian_filter1d(source["yaw"]*.000395/.000436,sigma=1.)
            stim = np.interp(t,t_ephys,source["stim"]) >= 2.5
            no_stim = ~stim
            eligible = ~maximum_filter1d(stim,size=501,mode="constant")
            eligible &= (t>=1)&(t<=t[-1]-1)
            calibration = eligible & (t<20)
            valid = eligible & (t>=20)
            centered_yaw = yaw-float(yaw[calibration].mean())
            inputs = np.zeros((len(t),2))
            individual = {}
            fig,axes = plt.subplots(len(labels)+1,1,figsize=(11,2.1*(len(labels)+1)))
            for i,label in enumerate(labels):
                voltage = source["ephys_A" if i==0 else "ephys_B"]
                fr,peaks,quality = firing_rate(voltage,fs,label[:2],t_ephys,t)
                flags = []
                if quality["rate_hz"]<1: flags.append("low_detected_rate")
                if quality["rate_hz"]>150: flags.append("high_detected_rate")
                if quality["isi_under_1ms_fraction"]>.05: flags.append("many_submillisecond_intervals")
                qc.append(dict(record=record,label=label,**quality,flags=";".join(flags)))
                individual[label] = fr
                sign = 1. if label.endswith("l") else -1.
                inputs[:,int(label[1])-1] += sign*(fr-float(fr[calibration].mean()))
                window = (t_ephys>=2)&(t_ephys<4)
                selected_peaks = peaks[(t_ephys[peaks]>=2)&(t_ephys[peaks]<4)]
                axes[i].plot(t_ephys[window],voltage[window],lw=.6)
                axes[i].scatter(t_ephys[selected_peaks],voltage[selected_peaks],s=12,color="red")
                axes[i].set(title=f"{record} {label}: fixed 2-4s spike QC",ylabel="mV")
            axes[-1].plot(t,yaw,lw=.7,label="yaw (deg/s)")
            axes[-1].plot(t,valid.astype(float)*max(1,np.std(yaw)),alpha=.5,label="eligible evaluation mask")
            axes[-1].set(xlabel="Time (s)",ylabel="deg/s")
            axes[-1].legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(out/"spike_qc"/(record+".png"),dpi=110)
            plt.close(fig)
        row = dict(t=t,y=centered_yaw,x=inputs,valid=valid,no_stim=no_stim,individual=individual,
                   yaw=yaw,labels=labels)
        processed[record] = row
        np.savez_compressed(out/"processed"/(record+".npz"),t=t,y=centered_yaw,x=inputs,valid=valid,
                            no_stim=no_stim,**individual)
        source_records.append(dict(record=record,labels=labels,file_id=manifest["source"]["id"],
                                   evaluation_samples=int(valid.sum()),calibration_samples=int(calibration.sum()),
                                   original_duration_s=int(np.prod(manifest["original_dimensions"]["ephys_A"]))/fs,
                                   extracted_duration_s=len(t_ephys)/fs))
        print(f"Preprocessed {record}: {valid.sum()} evaluation samples",flush=True)
    pd.DataFrame(qc).to_csv(out/"spike_qc.csv",index=False)
    (out/"records.json").write_text(json.dumps(source_records,indent=2),encoding="utf-8")
    return processed


def temporal_bases(row):
    return {tau:signal.lfilter([1-np.exp(-.01/tau)],[1,-np.exp(-.01/tau)],row["x"],axis=0) for tau in TAUS}


def features(row, bases, model, grid=None):
    if model=="static":
        x = row["x"]
    else:
        tf,ts,delay = grid
        fast,slow = bases[tf],bases[ts]
        if model=="shape_constrained":
            x = np.column_stack([slow[:,0],fast[:,1]-slow[:,1]])
        else:
            x = np.column_stack([fast[:,0],slow[:,0],fast[:,1],slow[:,1]])
        lag = round(delay*100)
        if lag:
            x = np.pad(x,((lag,0),(0,0)))[:len(x)]
    return np.column_stack([np.ones(len(x)),x])


def sufficient_statistics(x, y):
    baseline = float(np.mean(y*y))
    return x.T@x/len(y)/baseline, x.T@y/len(y)/baseline


def fit_statistics(gram, cross, ridge):
    penalty = np.diag(gram).copy()
    penalty[0] = 0.
    return np.linalg.solve(gram+ridge*np.diag(penalty),cross)


def score_statistics(beta, gram, cross):
    return float(1-2*beta@cross+beta@gram@beta)


def nested_comparison(records, out):
    names = list(records)
    bases = {name:temporal_bases(row) for name,row in records.items()}
    candidate_stats = {}
    for model in MODELS:
        grids = [None] if model=="static" else GRIDS
        for grid_i,grid in enumerate(grids):
            gs,qs = [],[]
            for name in names:
                row = records[name]
                mask = row["valid"]
                g,q = sufficient_statistics(features(row,bases[name],model,grid)[mask],row["y"][mask])
                gs.append(g); qs.append(q)
            candidate_stats[model,grid_i] = (np.asarray(gs),np.asarray(qs))
    metrics, selections, history, predicted = [],[],[],{name:{} for name in names}
    for heldout,name in enumerate(names):
        train = np.array([j for j in range(len(names)) if j!=heldout])
        row = records[name]
        for model in MODELS:
            choices = []
            for grid_i in range(1 if model=="static" else len(GRIDS)):
                gs,qs = candidate_stats[model,grid_i]
                total_g,total_q = gs[train].sum(axis=0),qs[train].sum(axis=0)
                for ridge in RIDGES:
                    inner_scores = []
                    for validation in train:
                        n = len(train)-1
                        beta = fit_statistics((total_g-gs[validation])/n,(total_q-qs[validation])/n,ridge)
                        inner_scores.append(score_statistics(beta,gs[validation],qs[validation]))
                    score = float(np.mean(inner_scores))
                    choices.append((score,grid_i,ridge))
                    history.append(dict(heldout=name,model=model,grid_index=grid_i,ridge=ridge,inner_NMSE=score))
            score,grid_i,ridge = min(choices)
            gs,qs = candidate_stats[model,grid_i]
            beta = fit_statistics(gs[train].mean(axis=0),qs[train].mean(axis=0),ridge)
            grid = None if model=="static" else GRIDS[grid_i]
            prediction = features(row,bases[name],model,grid)@beta
            predicted[name][model] = prediction
            valid = row["valid"]
            y,pred = row["y"][valid],prediction[valid]
            mse = float(np.mean((y-pred)**2))
            nmse = mse/float(np.mean(y*y))
            r2 = 1-mse/float(np.var(y)) if np.var(y)>0 else None
            corr = float(np.corrcoef(y,pred)[0,1]) if np.std(y)>0 and np.std(pred)>0 else None
            metrics.append(dict(record=name,model=model,n_samples=int(valid.sum()),NMSE=nmse,
                                skill_vs_calibration_mean=1-nmse,R2=r2,correlation=corr,RMSE_deg_s=np.sqrt(mse)))
            selections.append(dict(heldout=name,model=model,inner_NMSE=score,grid=grid,ridge=ridge,beta=beta.tolist()))
        print(f"Nested animal holdout completed: {name}",flush=True)
    pd.DataFrame(history).to_csv(out/"inner_selection_history.csv",index=False)
    frame = pd.DataFrame(metrics)
    frame.to_csv(out/"animal_holdout_metrics.csv",index=False)
    (out/"fold_models.json").write_text(json.dumps(selections,indent=2),encoding="utf-8")
    (out/"predictions").mkdir()
    for name,row in records.items():
        np.savez_compressed(out/"predictions"/(name+".npz"),t=row["t"],observed=row["y"],valid=row["valid"],**predicted[name])
    return frame


def author_kernels(records, author_dir, out):
    spec = importlib.util.spec_from_file_location("author_filter",author_dir/"filter_tools.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernels, descriptive = {},[]
    fig,axes = plt.subplots(1,2,figsize=(10,3.6),sharex=True)
    by_type = {"a1":[],"a2":[]}
    for name,row in records.items():
        for label in row["labels"]:
            # Match the author's Figure2 left-cell counts: same-type bilateral records contribute only left.
            if label.endswith("r"):
                continue
            mask = row["no_stim"]
            x,y = row["individual"][label][mask],row["yaw"][mask]
            n = round(.20*len(x))
            kernel,lags = module.get_linear_filter(x[:n],y[:n],window_length=4,sample_rate=100,freq_cut=12.5)
            kernel = module.lpf_linear_filter(kernel,bandwidth=7.5,fs=100)
            # Even-length np.flip in the source shifts zero by one sample.
            # Known causal, zero and anti-causal synthetic delays verify this axis.
            physical_lags = lags+.01
            kernels[name+"_"+label] = kernel
            kernels["physical_lags_s"] = physical_lags
            by_type[label[:2]].append(kernel)
            positive = (physical_lags>=0)&(physical_lags<=.5)
            peak_index = np.flatnonzero(positive)[np.argmax(np.abs(kernel[positive]))]
            area_abs = float(np.sum(np.abs(kernel[positive])))
            signed_area = float(np.sum(kernel[positive]))
            descriptive.append(dict(record=name,label=label,peak_abs=float(abs(kernel[peak_index])),
                                    peak_delay_s=float(physical_lags[peak_index]),
                                    cancellation_index=1-abs(signed_area)/area_abs if area_abs else None))
    for ax,kind in zip(axes,["a1","a2"]):
        array = np.asarray(by_type[kind])
        indices = np.argsort(physical_lags)
        shown = (physical_lags[indices]>=-.5)&(physical_lags[indices]<=.5)
        t = physical_lags[indices][shown]
        ax.plot(t,array[:,indices][:,shown].T,color="steelblue",alpha=.18,lw=.8)
        ax.plot(t,array.mean(axis=0)[indices][shown],color="black",lw=2)
        ax.axhline(0,color="grey",lw=.6); ax.axvline(0,color="grey",ls="--",lw=.6)
        ax.set(title=f"{kind}: {len(array)} observed animals",xlabel="Behavior delay from neural input (s)",ylabel="Author filter units")
    fig.suptitle("120s-prefix partial reproduction: fixed preprocessing, no significance claim",fontsize=10)
    fig.tight_layout()
    fig.savefig(out/"author_kernel_pilot.png",dpi=170)
    plt.close(fig)
    np.savez_compressed(out/"author_kernels.npz",**kernels)
    pd.DataFrame(descriptive).to_csv(out/"kernel_descriptors.csv",index=False)


def summarize(frame, out):
    summary = frame.groupby("model").agg(animals=("record","count"),mean_NMSE=("NMSE","mean"),
              median_NMSE=("NMSE","median"),mean_R2=("R2","mean"),mean_correlation=("correlation","mean"),
              mean_RMSE_deg_s=("RMSE_deg_s","mean")).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    pivot = frame.pivot(index="record",columns="model",values="NMSE")
    rng = np.random.default_rng(3035)
    resamples = rng.integers(0,len(pivot),(5000,len(pivot)))
    pairs = []
    for reference,candidate in [("generic_two_pole","shape_constrained"),("static","shape_constrained"),("static","generic_two_pole")]:
        delta = (pivot[candidate]-pivot[reference]).to_numpy()
        interval = np.quantile(delta[resamples].mean(axis=1),[.025,.975])
        pairs.append(dict(reference=reference,candidate=candidate,animals=len(delta),delta_NMSE=float(delta.mean()),
                          ci95_low=float(interval[0]),ci95_high=float(interval[1])))
    pd.DataFrame(pairs).to_csv(out/"paired_animal_statistics.csv",index=False)
    fig,ax = plt.subplots(figsize=(8,4))
    for j,model in enumerate(MODELS):
        values = pivot[model].to_numpy()
        ax.scatter(np.full(len(values),j)+np.linspace(-.12,.12,len(values)),values,alpha=.65,s=20)
        ax.scatter(j,values.mean(),marker="D",color="black",s=45)
    ax.axhline(1,color="grey",ls="--",label="Calibration-mean predictor")
    ax.set_xticks(range(len(MODELS)),MODELS)
    ax.set(ylabel="Animal holdout NMSE (lower is better)",title="Nested model selection; each point is one animal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"animal_holdout.png",dpi=170)
    plt.close(fig)
    result = dict(version=VERSION,animals=len(pivot),observed_left_cell_kernels=23,
                  shape_prior_vs_generic=pairs[0],summary=summary.to_dict(orient="records"),
                  scope="Exploratory fixed-prefix pilot, animal-grouped nested selection; not new closed-loop confirmation")
    (out/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    text = "# 真实数据初步验证\n\n20 只记录动物，各固定前 120 s；23 条左侧细胞响应核，29 条实际记录通道。"
    text += "前 20 s 仅作每只动物输入/行为基线校准，动态权重不在留出动物拟合。\n\n"
    text += "形状约束：DNa01 使用持续低通，DNa02 使用双低通之差；通用模型使用相同双极点和时间网格、独立读出权重。"
    text += "两者分别有 2/4 个读出增益及截距；每个动态模型每折候选 150 个，全部在内层动物留一选择。\n\n"
    text += "| 模型 | 平均 NMSE | 中位 NMSE | 平均 R² | 平均 RMSE deg/s |\n|---|---:|---:|---:|---:|\n"
    for row in summary.to_dict(orient="records"):
        text += f"| {row['model']} | {row['mean_NMSE']:.4f} | {row['median_NMSE']:.4f} | {row['mean_R2']:.4f} | {row['mean_RMSE_deg_s']:.2f} |\n"
    pair = pairs[0]
    text += f"\n形状约束减通用模型的 NMSE：{pair['delta_NMSE']:+.4f}，动物配对描述性 95% 区间 [{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}]。"
    text += "正值表示形状约束更差。所有动物与实际预测均保留，没有根据结果删动物、改阈值或追加配方。\n\n"
    text += "原作者滤波函数已直接执行；仅为局部复现：采用固定阈值、120s 前缀、简化行为平滑。"
    text += "原方法拼接无刺激时间后计算谱核，可能引入拼接边界；该诊断与保持真实时间的预测比较分别保存。"
    text += "本批 R² 按 1−SSE/SST 定义计算；没有沿用上游 variance_explained 函数返回的相关系数。"
    text += "不能据此断言完整论文已经复现、神经因果机制成立或机器人控制器已校准。\n\n"
    text += "生理核的输入是放电、输出是行为；旧 Bio 的输入是误差、输出是动作，两者不能直接视为同一个滤波器。"
    text += "仅 3 只动物同时记录两类型，其余缺少部分输入，不能支持两类通路的普遍因果必要性。"
    text += "未测类型在设计矩阵的相应列置零仅表示预测中省略该输入，不代表真实神经元沉默。"
    text += "自动检出的脉冲没有人工真值；spike_qc.csv 和逐记录原始波形图保留检测异常。\n\n"
    text += "本批是观察性初步验证，不是独立确认，也不修改 Phase 3；区间重采样已保存的留出预测，不包含重新拟合模型的变异。"
    text += "完整比较结果见 summary.csv、paired_animal_statistics.csv。\n"
    (out/"result.md").write_text(text,encoding="utf-8")
    print(summary.to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix",type=Path,required=True)
    parser.add_argument("--author",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    recipe = protocol()
    if args.prepare:
        args.out.mkdir(parents=True,exist_ok=False)
        (args.out/"protocol.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
        source = args.out/"source"
        source.mkdir()
        for name in ["physiology_pilot.py","ephys_prefix.py","fetch_ephys.py"]:
            shutil.copy2(Path(__file__).with_name(name),source/name)
        return
    stored = json.loads((args.out/"protocol.json").read_text(encoding="utf-8"))
    if stored!=recipe:
        raise ValueError("Prepared recipe differs; preserve old run and prepare a separate version")
    with (args.out/"ANALYSIS_STARTED.json").open("x",encoding="utf-8") as marker:
        json.dump(dict(version=VERSION,date=pd.Timestamp.now(tz="Asia/Taipei").isoformat()),marker,indent=2)
    records = preprocess(args.prefix,args.out)
    frame = nested_comparison(records,args.out)
    author_kernels(records,args.author,args.out)
    summarize(frame,args.out)
    (args.out/"complete.json").write_text(json.dumps(dict(version=VERSION,
        date=pd.Timestamp.now(tz="Asia/Taipei").isoformat(),animals=len(records),
        animal_model_evaluations=len(frame)),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
