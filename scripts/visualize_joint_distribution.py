#!/usr/bin/env python3
"""
关节位置分布可视化工具
用于分析pkl文件中关节位置数据的分布情况，检查数据多样性

使用Dash创建交互式Web界面，支持：
1. 关节位置直方图分布
2. 关节位置箱线图
3. 关节位置散点图
4. 统计信息面板
"""

import os
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, callback
import glob
from collections import defaultdict
import argparse


class JointDistributionAnalyzer:
    """关节位置分布分析器"""
    
    def __init__(self, data_folder):
        """
        初始化分析器
        
        Args:
            data_folder: 数据文件夹路径
        """
        self.data_folder = data_folder
        self.episodes_data = {}
        self.joint_stats = {}
        self.num_joints = 0
        
    def load_episodes(self):
        """加载所有episode数据"""
        print(f"🔍 开始扫描数据文件夹: {self.data_folder}")
        
        # 获取所有pkl文件
        pkl_files = glob.glob(os.path.join(self.data_folder, "*.pkl"))
        
        if not pkl_files:
            print(f"❌ 在 {self.data_folder} 中未找到.pkl文件")
            return False
            
        print(f"📁 找到 {len(pkl_files)} 个pkl文件")
        
        # 加载每个文件
        for i, pkl_path in enumerate(pkl_files):
            filename = os.path.basename(pkl_path)
            print(f"📖 加载文件 {i+1}/{len(pkl_files)}: {filename}")
            
            try:
                with open(pkl_path, 'rb') as f:
                    data = pickle.load(f)
                
                # 检查数据结构
                if '/observations/qpos' not in data:
                    print(f"⚠️  文件 {filename} 中没有找到关节位置数据 (/observations/qpos)")
                    continue
                    
                qpos_data = data['/observations/qpos']
                if not qpos_data:
                    print(f"⚠️  文件 {filename} 中关节位置数据为空")
                    continue
                
                # 存储数据
                episode_name = os.path.splitext(filename)[0]
                self.episodes_data[episode_name] = {
                    'qpos': qpos_data,
                    'file_path': pkl_path
                }
                
                # 确定关节数量
                if self.num_joints == 0:
                    self.num_joints = len(qpos_data[0]) if qpos_data else 0
                    print(f"🤖 检测到 {self.num_joints} 个关节")
                    
            except Exception as e:
                print(f"❌ 加载文件 {filename} 失败: {e}")
                continue
        
        print(f"✅ 成功加载 {len(self.episodes_data)} 个episode")
        return len(self.episodes_data) > 0
    
    def compute_statistics(self):
        """计算关节位置统计信息"""
        print("📊 开始计算统计信息...")
        
        # 收集所有关节位置数据
        all_joint_data = defaultdict(list)
        
        for episode_name, episode_data in self.episodes_data.items():
            qpos_data = episode_data['qpos']
            
            # 遍历每个时间步
            for timestep in qpos_data:
                for joint_idx in range(self.num_joints):
                    all_joint_data[joint_idx].append(timestep[joint_idx])
        
        # 计算统计信息
        for joint_idx in range(self.num_joints):
            joint_positions = np.array(all_joint_data[joint_idx])
            
            self.joint_stats[joint_idx] = {
                'mean': np.mean(joint_positions),
                'std': np.std(joint_positions),
                'min': np.min(joint_positions),
                'max': np.max(joint_positions),
                'median': np.median(joint_positions),
                'q25': np.percentile(joint_positions, 25),
                'q75': np.percentile(joint_positions, 75),
                'count': len(joint_positions),
                'range': np.max(joint_positions) - np.min(joint_positions)
            }
        
        print("✅ 统计信息计算完成")
        
    def create_distribution_plot(self, joint_idx, plot_type='timeseries'):
        """
        创建关节位置分布图
        
        Args:
            joint_idx: 关节索引
            plot_type: 图表类型 ('histogram', 'box', 'timeseries', 'all_timeseries')
        """
        if plot_type == 'timeseries':
            # 为单个关节创建时间序列图
            fig = go.Figure()
            
            # 为每个episode创建不同颜色的线条
            colors = px.colors.qualitative.Set3
            episode_names = list(self.episodes_data.keys())
            
            for i, (episode_name, episode_data) in enumerate(self.episodes_data.items()):
                qpos_data = episode_data['qpos']
                joint_positions = [timestep[joint_idx] for timestep in qpos_data]
                # 每个episode都从时间0开始
                time_steps = list(range(len(joint_positions)))
                
                fig.add_trace(go.Scatter(
                    x=time_steps,
                    y=joint_positions,
                    mode='lines',
                    line=dict(width=1, color=colors[i % len(colors)]),
                    opacity=0.8
                ))
            
            fig.update_layout(
                title=f'关节 {joint_idx} 时间序列分布',
                xaxis_title='时间戳',
                yaxis_title='关节位置',
                hovermode='x unified',
                # legend=dict(
                #     orientation="h",
                #     yanchor="bottom",
                #     y=-0.2,
                #     xanchor="right",
                #     x=1
                # )
            )
            
        elif plot_type == 'all_timeseries':
            # 创建所有关节的时间序列对比图
            fig = make_subplots(
                rows=self.num_joints, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=[f'关节 {i}' for i in range(self.num_joints)],
                specs=[[{"secondary_y": False}] for _ in range(self.num_joints)]
            )
            
            colors = px.colors.qualitative.Set1
            
            # 找到最长的episode长度用于设置统一的x轴范围
            max_episode_length = max(len(episode_data['qpos']) for episode_data in self.episodes_data.values())
            
            # 为每个关节添加轨迹
            for joint_idx_plot in range(self.num_joints):
                for episode_name, episode_data in self.episodes_data.items():
                    qpos_data = episode_data['qpos']
                    joint_positions = [timestep[joint_idx_plot] for timestep in qpos_data]
                    # 每个episode都从时间0开始
                    time_steps = list(range(len(joint_positions)))
                    
                    fig.add_trace(
                        go.Scatter(
                            x=time_steps,
                            y=joint_positions,
                            mode='lines',
                            line=dict(width=0.8, color=colors[0]),
                            opacity=0.7,
                            showlegend=False
                        ),
                        row=joint_idx_plot + 1, col=1
                    )
            
            # 设置布局
            total_episodes = len(self.episodes_data)
            # 动态计算高度：每个关节至少需要100px高度，加上标题和边距
            dynamic_height = max(600, 120 * self.num_joints + 100)
            fig.update_layout(
                title=f'所有关节时间序列对比 (共{self.num_joints}个关节, {total_episodes}个episode)',
                height=dynamic_height,
                hovermode='x unified',
                showlegend=False
            )
            
            # 为每个子图设置轴标签
            for i in range(self.num_joints):
                # Y轴标签
                fig.update_yaxes(
                    title_text=f'关节 {i} 位置', 
                    row=i+1, col=1,
                    title_font=dict(size=10)
                )
                
                # X轴标签 - 只在最后一个子图显示
                if i == self.num_joints - 1:
                    fig.update_xaxes(
                        title_text="时间戳", 
                        row=i+1, col=1,
                        title_font=dict(size=12)
                    )
                else:
                    # 其他子图的x轴不显示标签但保持刻度
                    fig.update_xaxes(
                        row=i+1, col=1,
                        showticklabels=False,
                        title=""
                    )
            
            # 确保所有子图的x轴范围一致（基于最长的episode）
            for i in range(self.num_joints):
                fig.update_xaxes(range=[0, max_episode_length], row=i+1, col=1)
                
        elif plot_type == 'histogram':
            # 收集该关节的所有位置数据
            joint_positions = []
            episode_labels = []
            
            for episode_name, episode_data in self.episodes_data.items():
                qpos_data = episode_data['qpos']
                for timestep in qpos_data:
                    joint_positions.append(timestep[joint_idx])
                    episode_labels.append(episode_name)
            
            joint_positions = np.array(joint_positions)
            
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=joint_positions,
                nbinsx=50,
                opacity=0.7
            ))
            fig.update_layout(
                title=f'关节 {joint_idx} 位置分布直方图',
                xaxis_title='关节位置',
                yaxis_title='频次',
                showlegend=False
            )
            
        elif plot_type == 'box':
            # 收集该关节的所有位置数据
            joint_positions = []
            episode_labels = []
            
            for episode_name, episode_data in self.episodes_data.items():
                qpos_data = episode_data['qpos']
                for timestep in qpos_data:
                    joint_positions.append(timestep[joint_idx])
                    episode_labels.append(episode_name)
            
            joint_positions = np.array(joint_positions)
            
            fig = go.Figure()
            fig.add_trace(go.Box(
                y=joint_positions,
                name=f'关节 {joint_idx}',
                boxpoints='outliers'
            ))
            fig.update_layout(
                title=f'关节 {joint_idx} 位置箱线图',
                yaxis_title='关节位置',
                showlegend=False
            )
        
        return fig
    
    def create_all_joints_comparison(self):
        """创建所有关节的对比图"""
        # 准备数据
        joint_data = {}
        for joint_idx in range(self.num_joints):
            positions = []
            for episode_name, episode_data in self.episodes_data.items():
                qpos_data = episode_data['qpos']
                for timestep in qpos_data:
                    positions.append(timestep[joint_idx])
            joint_data[f'关节 {joint_idx}'] = positions
        
        # 创建箱线图对比
        fig = go.Figure()
        for joint_name, positions in joint_data.items():
            fig.add_trace(go.Box(
                y=positions,
                boxpoints='outliers'
            ))
        
        # 动态计算高度：每个关节至少需要80px高度，加上标题和边距
        dynamic_height = max(400, self.num_joints * 80 + 150)
        
        fig.update_layout(
            title=f'所有关节位置分布对比 (共{self.num_joints}个关节)',
            yaxis_title='关节位置',
            xaxis_title='关节',
            showlegend=False,
            height=dynamic_height
        )
        
        return fig
    
    def create_statistics_table(self):
        """创建统计信息表格"""
        stats_data = []
        for joint_idx in range(self.num_joints):
            stats = self.joint_stats[joint_idx]
            stats_data.append({
                '关节': f'关节 {joint_idx}',
                '均值': f"{stats['mean']:.4f}",
                '标准差': f"{stats['std']:.4f}",
                '最小值': f"{stats['min']:.4f}",
                '最大值': f"{stats['max']:.4f}",
                '中位数': f"{stats['median']:.4f}",
                '范围': f"{stats['range']:.4f}",
                '数据点': f"{stats['count']}"
            })
        
        df = pd.DataFrame(stats_data)
        
        # 创建表格图
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=list(df.columns),
                fill_color='lightblue',
                align='center',
                font=dict(size=12)
            ),
            cells=dict(
                values=[df[col] for col in df.columns],
                fill_color='white',
                align='center',
                font=dict(size=11)
            )
        )])
        
        # 动态计算表格高度：每个关节一行，至少需要300px
        table_height = max(400, len(stats_data) * 40 + 120)
        
        fig.update_layout(
            title='关节位置统计信息汇总',
            height=table_height
        )
        
        return fig


def create_dash_app(analyzer):
    """创建Dash应用"""
    app = dash.Dash(__name__)
    
    # 布局
    app.layout = html.Div([
        html.H1("🤖 关节位置分布可视化分析工具", 
                style={'textAlign': 'center', 'color': '#2c3e50'}),
        
        html.Div([
            html.H3("📊 数据概览", style={'color': '#34495e'}),
            html.P(f"总Episode数: {len(analyzer.episodes_data)}", id="episode-count"),
            html.P(f"关节数量: {analyzer.num_joints}", id="joint-count"),
        ], style={'textAlign': 'center', 'margin': '20px'}),
        
        html.Div([
            html.Label("选择关节: ", style={'fontWeight': 'bold'}),
            dcc.Dropdown(
                id='joint-dropdown',
                options=[{'label': f'关节 {i}', 'value': i} 
                        for i in range(analyzer.num_joints)],
                value=0,
                style={'width': '200px', 'display': 'inline-block', 'margin': '10px'}
            ),
            
            html.Label("图表类型: ", style={'fontWeight': 'bold', 'marginLeft': '20px'}),
            dcc.Dropdown(
                id='plot-type-dropdown',
                options=[
                    {'label': '单关节时间序列', 'value': 'timeseries'},
                    {'label': '所有关节对比', 'value': 'all_timeseries'},
                    {'label': '直方图', 'value': 'histogram'},
                    {'label': '箱线图', 'value': 'box'}
                ],
                value='timeseries',
                style={'width': '200px', 'display': 'inline-block', 'margin': '10px'}
            ),
            
            # 添加关节选择状态显示
            html.Div(id='joint-selection-status', 
                    style={'margin': '10px', 'fontStyle': 'italic', 'color': '#666'})
        ], style={'textAlign': 'center', 'margin': '20px'}),
        
        # 主要图表区域
        dcc.Graph(id='main-plot', style={'minHeight': '600px'}),
        
        html.Hr(),
        
        html.H3("🔍 所有关节对比", style={'textAlign': 'center', 'color': '#34495e'}),
        dcc.Graph(id='comparison-plot', style={'minHeight': '500px'}),
        
        html.Hr(),
        
        html.H3("📈 统计信息汇总", style={'textAlign': 'center', 'color': '#34495e'}),
        dcc.Graph(id='statistics-table', style={'height': '450px'}),
        
    ], style={'fontFamily': 'Arial, sans-serif', 'margin': '20px', 'minHeight': '100vh'})
    
    # 回调函数
    @app.callback(
        [Output('main-plot', 'figure'),
         Output('comparison-plot', 'figure'),
         Output('statistics-table', 'figure'),
         Output('joint-dropdown', 'disabled'),
         Output('joint-selection-status', 'children')],
        [Input('joint-dropdown', 'value'),
         Input('plot-type-dropdown', 'value')]
    )
    def update_plots(selected_joint, plot_type):
        # 检查是否选择"所有关节对比"模式
        is_all_joints_mode = (plot_type == 'all_timeseries')
        
        # 更新主要图表
        if is_all_joints_mode:
            # 如果是所有关节对比，主图显示所有关节时间序列
            main_fig = analyzer.create_distribution_plot(0, 'all_timeseries')
            
            # 对比图显示直方图对比
            comparison_fig = analyzer.create_all_joints_comparison()
            
            # 禁用关节选择
            joint_disabled = True
            status_text = "🔍 当前显示所有关节对比，关节选择已禁用"
        else:
            # 其他情况下，主图显示单个关节的选定图表类型
            main_fig = analyzer.create_distribution_plot(selected_joint, plot_type)
            
            # 对比图显示所有关节的时间序列概览
            comparison_fig = analyzer.create_distribution_plot(0, 'all_timeseries')
            
            # 启用关节选择
            joint_disabled = False
            status_text = f"📊 当前查看: 关节 {selected_joint} 的 {plot_type} 图表"
        
        # 更新统计表格（保持不变）
        stats_fig = analyzer.create_statistics_table()
        
        return main_fig, comparison_fig, stats_fig, joint_disabled, status_text
    
    return app


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='关节位置分布可视化工具')
    parser.add_argument('--data-folder', type=str, 
                       default='/root/autodl-tmp/aloha_arm_only_trimmed',
                       help='数据文件夹路径')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                       help='Dash服务器主机地址')
    parser.add_argument('--port', type=int, default=8050,
                       help='Dash服务器端口')
    
    args = parser.parse_args()
    
    # 检查数据文件夹
    if not os.path.exists(args.data_folder):
        print(f"❌ 数据文件夹不存在: {args.data_folder}")
        return
    
    print("=" * 60)
    print("🤖 关节位置分布可视化分析工具")
    print("=" * 60)
    print(f"📁 数据文件夹: {args.data_folder}")
    print(f"🌐 服务器地址: http://{args.host}:{args.port}")
    print("=" * 60)
    
    # 创建分析器
    analyzer = JointDistributionAnalyzer(args.data_folder)
    
    # 加载数据
    if not analyzer.load_episodes():
        print("❌ 数据加载失败，退出程序")
        return
    
    # 计算统计信息
    analyzer.compute_statistics()
    
    # 创建Dash应用
    app = create_dash_app(analyzer)
    
    print("🚀 启动可视化服务器...")
    print(f"📱 请在浏览器中访问: http://{args.host}:{args.port}")
    print("💡 使用说明:")
    print("   - 选择不同的关节查看分布情况")
    print("   - 切换图表类型（时间序列/所有关节对比/直方图/箱线图）")
    print("   - 时间序列图显示每个episode的关节位置变化")
    print("   - 所有关节对比图以子图形式展示每个关节的时间序列")
    print("   - 线条设置得很细，便于区分不同episode")
    print("   - 查看详细的统计信息表格")
    print("   - 按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    # 启动服务器
    try:
        app.run(debug=False, host=args.host, port=args.port)
    except KeyboardInterrupt:
        print("\n👋 服务器已停止")
    except Exception as e:
        print(f"❌ 服务器启动失败: {e}")


if __name__ == "__main__":
    main()