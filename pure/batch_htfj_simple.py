"""
简化的批量处理HTFJ-01_001系列DAT文件
"""

import os
import sys
import time
from pathlib import Path
from glob import glob

# 导入我们已经测试过的完整处理脚本
sys.path.append('.')

def main():
    """主函数"""
    print("="*80)
    print("BATCH PROCESSING: HTFJ-01_001 SERIES")
    print("="*80)
    
    # 获取所有HTFJ-01_001开头的DAT文件
    input_dir = "surface_data/surface_data"
    pattern = os.path.join(input_dir, "HTFJ-01_001*.dat")
    dat_files = glob(pattern)
    dat_files.sort()
    
    print(f"Found {len(dat_files)} HTFJ-01_001 DAT files")
    
    if not dat_files:
        print("No HTFJ-01_001 DAT files found!")
        return
    
    # 创建输出基础目录
    output_base_dir = Path("batch_htfj_01_001_results")
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {output_base_dir}")
    
    # 处理每个文件
    successful_files = []
    failed_files = []
    
    start_time = time.time()
    
    for i, dat_file in enumerate(dat_files):
        file_stem = Path(dat_file).stem
        print(f"\n{'='*60}")
        print(f"Processing file {i+1}/{len(dat_files)}: {file_stem}")
        print(f"{'='*60}")
        
        # 为每个文件创建单独的输出目录
        file_output_dir = output_base_dir / file_stem
        file_output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # 调用完整的单文件处理函数
            result = process_single_htfj_file(dat_file, str(file_output_dir))
            
            if result:
                successful_files.append(file_stem)
                print(f"✅ Successfully processed: {file_stem}")
            else:
                failed_files.append(file_stem)
                print(f"❌ Failed to process: {file_stem}")
                
        except Exception as e:
            failed_files.append(file_stem)
            print(f"❌ Error processing {file_stem}: {e}")
            import traceback
            traceback.print_exc()
    
    # 生成汇总报告
    total_time = time.time() - start_time
    generate_summary_report(output_base_dir, successful_files, failed_files, total_time)
    
    print("\n" + "="*80)
    print("BATCH PROCESSING COMPLETED!")
    print(f"Total files: {len(dat_files)}")
    print(f"Successful: {len(successful_files)}")
    print(f"Failed: {len(failed_files)}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Results saved to: {output_base_dir}")
    print("="*80)


def process_single_htfj_file(dat_file_path: str, output_dir: str) -> bool:
    """处理单个HTFJ文件，使用已经测试过的完整流程"""
    
    # 导入已经测试过的组件
    from test_complete_single_file import (
        CompleteDATParser, CompletePLTWriter, CompleteDownsampler,
        SimpleGenerator, SimpleTrainer
    )
    import torch
    import torch.nn as nn
    import numpy as np
    import json
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建日志文件
        log_file = os.path.join(output_dir, "processing_log.txt")
        report_file = os.path.join(output_dir, "evaluation_report.json")
        
        def log_message(message):
            print(f"  {message}")
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
        
        # 初始化日志
        with open(log_file, 'w', encoding='utf-8') as f:
            f.write(f"Processing Log for {os.path.basename(dat_file_path)}\n")
            f.write(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*80 + "\n")
        
        start_time = time.time()
        
        # 1. 解析DAT文件
        log_message("1. Parsing DAT file...")
        parser = CompleteDATParser()
        hr_data = parser.parse_dat_file(dat_file_path)
        
        # 2. 保存原始HR数据
        log_message("2. Saving original HR data...")
        plt_writer = CompletePLTWriter()
        original_plt = os.path.join(output_dir, "01_original_hr.plt")
        plt_writer.write_plt_file(
            original_plt,
            hr_data['nodes'],
            hr_data['features'],
            hr_data['connectivity'],
            title=f"Original HR: {os.path.basename(dat_file_path)}"
        )
        
        # 3. 生成多个LR样本
        log_message("3. Generating LR samples...")
        downsampler = CompleteDownsampler()
        lr_results = []
        
        ratios = [0.3, 0.5, 0.7]
        for ratio in ratios:
            log_message(f"  Generating LR sample with ratio {ratio}...")
            lr_data = downsampler.downsample(hr_data, ratio)
            
            lr_plt = os.path.join(output_dir, f"02_lr_ratio_{ratio:.1f}.plt")
            plt_writer.write_plt_file(
                lr_plt,
                lr_data['nodes'],
                lr_data['features'],
                lr_data['connectivity'],
                title=f"LR Data (ratio={ratio})"
            )
            
            lr_results.append({
                'ratio': ratio,
                'data': lr_data,
                'plt_file': lr_plt
            })
        
        # 4. 训练生成器
        log_message("4. Training generator...")
        input_dim = hr_data['features'].shape[1]
        generator = SimpleGenerator(input_dim, hidden_dim=256).to(device)
        
        trainer = SimpleTrainer(generator, device, log_file)
        
        # 准备训练数据
        hr_features = torch.tensor(hr_data['features'], dtype=torch.float32)
        
        training_data = []
        for lr_info in lr_results:
            lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32)
            training_data.append(lr_features)
        
        # 训练
        training_results = trainer.train(training_data, hr_features, num_epochs=50)
        
        # 保存模型
        model_path = os.path.join(output_dir, "03_trained_generator.pth")
        torch.save({
            'generator_state_dict': generator.state_dict(),
            'training_results': training_results,
            'input_dim': input_dim
        }, model_path)
        
        # 5. 生成HR重构
        log_message("5. Generating HR reconstructions...")
        generated_results = []
        
        for i, lr_info in enumerate(lr_results):
            lr_features = torch.tensor(lr_info['data']['features'], dtype=torch.float32).to(device)
            
            generator.eval()
            with torch.no_grad():
                predicted_features = generator(lr_features)
                
                hr_nodes_count = hr_data['nodes'].shape[0]
                if predicted_features.size(0) != hr_nodes_count:
                    repeat_factor = hr_nodes_count // predicted_features.size(0) + 1
                    predicted_features = predicted_features.repeat(repeat_factor, 1)[:hr_nodes_count]
                
                predicted_features = predicted_features.cpu().numpy()
            
            generated_plt = os.path.join(output_dir, f"04_generated_hr_from_r{lr_info['ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                generated_plt,
                hr_data['nodes'],
                predicted_features,
                hr_data['connectivity'],
                title=f"Generated HR from r={lr_info['ratio']}"
            )
            
            generated_results.append({
                'source_ratio': lr_info['ratio'],
                'plt_file': generated_plt,
                'features': predicted_features
            })
        
        # 6. 误差分析
        log_message("6. Performing error analysis...")
        original_features = hr_data['features']
        evaluation_metrics = {}
        
        for gen_info in generated_results:
            predicted_features = gen_info['features']
            absolute_error = np.abs(original_features - predicted_features)
            relative_error = np.abs(original_features - predicted_features) / (np.abs(original_features) + 1e-8)
            
            # 保存误差PLT文件
            abs_error_plt = os.path.join(output_dir, f"05_abs_error_r{gen_info['source_ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                abs_error_plt,
                hr_data['nodes'],
                absolute_error,
                hr_data['connectivity'],
                title=f"Absolute Error r={gen_info['source_ratio']}"
            )
            
            rel_error_plt = os.path.join(output_dir, f"05_rel_error_r{gen_info['source_ratio']:.1f}.plt")
            plt_writer.write_plt_file(
                rel_error_plt,
                hr_data['nodes'],
                relative_error,
                hr_data['connectivity'],
                title=f"Relative Error r={gen_info['source_ratio']}"
            )
            
            # 计算指标
            mse = np.mean((original_features - predicted_features) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(original_features - predicted_features))
            
            evaluation_metrics[f'ratio_{gen_info["source_ratio"]:.1f}'] = {
                'rmse': float(rmse),
                'mae': float(mae),
                'mse': float(mse)
            }
            
            log_message(f"  Ratio {gen_info['source_ratio']}: RMSE={rmse:.6f}, MAE={mae:.6f}")
        
        # 保存评估报告
        total_time = time.time() - start_time
        evaluation_report = {
            'file_info': {
                'input_file': dat_file_path,
                'processing_time': total_time,
                'device': str(device)
            },
            'data_info': {
                'original_nodes': int(hr_data['nodes'].shape[0]),
                'original_triangles': int(hr_data['connectivity'].shape[0]),
                'features_dim': int(hr_data['features'].shape[1])
            },
            'training_info': training_results,
            'evaluation_metrics': evaluation_metrics
        }
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(evaluation_report, f, indent=2, ensure_ascii=False)
        
        log_message(f"Processing completed in {total_time:.2f} seconds")
        
        return True
        
    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def generate_summary_report(output_base_dir: Path, successful_files: list, 
                           failed_files: list, total_time: float):
    """生成汇总报告"""
    summary_file = output_base_dir / "BATCH_SUMMARY_REPORT.md"
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("# HTFJ-01_001 Batch Processing Summary Report\n\n")
        f.write(f"**Processing Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Total Files:** {len(successful_files) + len(failed_files)}\n")
        f.write(f"**Successful:** {len(successful_files)}\n")
        f.write(f"**Failed:** {len(failed_files)}\n")
        f.write(f"**Total Processing Time:** {total_time:.2f} seconds\n\n")
        
        if successful_files:
            f.write("## Successful Files\n\n")
            for file in successful_files:
                f.write(f"- ✅ {file}\n")
            f.write("\n")
        
        if failed_files:
            f.write("## Failed Files\n\n")
            for file in failed_files:
                f.write(f"- ❌ {file}\n")
            f.write("\n")
        
        f.write("## File Structure\n\n")
        f.write("Each successful file has its own directory with the following structure:\n")
        f.write("```\n")
        f.write("filename/\n")
        f.write("├── 01_original_hr.plt\n")
        f.write("├── 02_lr_ratio_0.3.plt\n")
        f.write("├── 02_lr_ratio_0.5.plt\n")
        f.write("├── 02_lr_ratio_0.7.plt\n")
        f.write("├── 03_trained_generator.pth\n")
        f.write("├── 04_generated_hr_from_r0.3.plt\n")
        f.write("├── 04_generated_hr_from_r0.5.plt\n")
        f.write("├── 04_generated_hr_from_r0.7.plt\n")
        f.write("├── 05_abs_error_r0.3.plt\n")
        f.write("├── 05_abs_error_r0.5.plt\n")
        f.write("├── 05_abs_error_r0.7.plt\n")
        f.write("├── 05_rel_error_r0.3.plt\n")
        f.write("├── 05_rel_error_r0.5.plt\n")
        f.write("├── 05_rel_error_r0.7.plt\n")
        f.write("├── processing_log.txt\n")
        f.write("└── evaluation_report.json\n")
        f.write("```\n")
    
    print(f"Summary report saved to: {summary_file}")


if __name__ == "__main__":
    main()