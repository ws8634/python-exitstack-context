import sys
import os
import time
import logging
import tracemalloc
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context_managers import (
    SafeFileContext,
    TimerContext,
    ExceptionHandlerContext,
    ThreadLockContext,
    DatabaseConnectionPool,
    DatabaseConnectionContext,
    MemoryMonitorContext,
    timer_context,
    safe_logger,
    NestedContextManager,
    BaseContext,
    AsyncBaseContext,
    AsyncSafeFileContext,
    AsyncTimerContext,
    AsyncMemoryMonitorContext,
    AsyncLockContext,
    AsyncDatabaseConnectionPool,
    AsyncDatabaseConnectionContext,
    AsyncNestedContextManager,
    SharedCounter,
    PerformanceMetrics,
)

from iterators import (
    LargeFileIterator,
    PaginationIterator,
    FilterDedupIterator,
    StatefulIterator,
    BatchIterator,
    MemoryEfficientIterator,
    CombinedIterator,
    IteratorState,
    BaseIterator,
    CheckpointIterator,
    PersistentIteratorWrapper,
    AsyncBaseIterator,
    AsyncFileIterator,
    AsyncListIterator,
    AsyncPaginationIterator,
    AsyncRateLimitedIterator,
    create_iterator_with_checkpoint,
    create_persistent_iterator,
)

from generators import (
    DataPipeline,
    data_pipeline_builder,
    RateLimiter,
    rate_limited,
    PausableGenerator,
    CoopPausableGenerator,
    infinite_counter,
    infinite_fibonacci,
    infinite_prime,
    infinite_random,
    GeneratorComposer,
    transform_pipeline,
    batch_generator,
    sliding_window,
    GeneratorState,
    AsyncDataPipeline,
    AsyncRateLimiter,
    async_rate_limited,
    AsyncPausableGenerator,
    async_infinite_counter,
    AsyncGeneratorComposer,
    async_transform_pipeline,
    async_batch_generator,
    async_sliding_window,
    ParallelProcessor,
    AsyncParallelProcessor,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("DEMO")


def print_section(title: str):
    line = "=" * 80
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}\n")
    logger.info(f"=== {title} ===")


def create_test_file(file_path: str, lines: int = 1000):
    logger.info(f"创建测试文件: {file_path}，共 {lines} 行")
    with open(file_path, 'w', encoding='utf-8') as f:
        for i in range(lines):
            f.write(f"Line {i + 1}: This is a test line for demonstration purposes.\n")
    logger.info(f"测试文件创建完成: {file_path}")


def demo_context_managers():
    print_section("1. 上下文管理器演示 (Context Managers)")

    test_file = "test_file.txt"
    create_test_file(test_file, 500)

    logger.info("\n--- 1.1 SafeFileContext: 文件安全打开关闭 ---")
    with SafeFileContext(test_file, 'r') as f:
        content = f.read(100)
        logger.info(f"读取内容 (前100字符): {content[:50]}...")

    logger.info("\n--- 1.2 TimerContext: 计时统计 ---")
    with TimerContext("计算任务") as timer:
        time.sleep(0.5)
        result = sum(range(1000000))
        logger.info(f"计算结果: sum(1000000) = {result}")
    logger.info(f"总耗时: {timer.elapsed:.6f} 秒")

    logger.info("\n--- 1.3 ExceptionHandlerContext: 异常捕获 ---")
    def error_callback(info):
        logger.info(f"[回调函数] 收到异常信息: {info}")

    with ExceptionHandlerContext("测试异常处理器", callback=error_callback):
        logger.info("执行可能抛出异常的代码...")
        1 / 0
    logger.info("程序继续执行（异常已被捕获）")

    logger.info("\n--- 1.4 ThreadLockContext: 线程锁 ---")
    shared_counter = [0]
    lock = threading.Lock()

    def increment():
        with ThreadLockContext(lock):
            for _ in range(1000):
                shared_counter[0] += 1

    threads = [threading.Thread(target=increment) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    logger.info(f"计数器最终值 (预期 5000): {shared_counter[0]}")

    logger.info("\n--- 1.5 DatabaseConnectionPool & DatabaseConnectionContext ---")
    pool = DatabaseConnectionPool(max_connections=3)

    with DatabaseConnectionContext(pool) as conn1:
        result1 = conn1.execute("SELECT * FROM users LIMIT 10")
        logger.info(f"查询结果: {result1}")

        with DatabaseConnectionContext(pool) as conn2:
            result2 = conn2.execute("INSERT INTO logs VALUES ('test')")
            logger.info(f"插入结果: {result2}")

    logger.info(f"连接池使用状态 - 可用: {len(pool._available)}, 池中: {len(pool._pool)}")

    logger.info("\n--- 1.6 MemoryMonitorContext: 内存监控 ---")
    with MemoryMonitorContext("内存测试"):
        big_list = []
        for i in range(10000):
            big_list.append(str(i) * 100)
        logger.info(f"创建了 {len(big_list)} 个字符串对象")

    logger.info("\n--- 1.7 装饰器方式的上下文管理器 ---")
    @timer_context("装饰器测试")
    def slow_function():
        time.sleep(0.2)
        logger.info("函数执行中...")

    slow_function()

    try:
        with safe_logger("安全日志上下文"):
            raise ValueError("测试异常")
    except ValueError as e:
        logger.info(f"异常已传播: {e}")

    logger.info("\n--- 1.8 NestedContextManager (ExitStack) 多层上下文嵌套 ---")
    with NestedContextManager("多层上下文") as stack:
        ctx1 = stack.enter_context(TimerContext("嵌套计时器1"))
        ctx2 = stack.enter_context(SafeFileContext(test_file, 'r'))
        ctx3 = stack.enter_context(MemoryMonitorContext("嵌套内存监控"))

        logger.info("所有上下文已进入，正在执行业务逻辑...")
        content = ctx2.read(50)
        logger.info(f"读取内容: {content[:30]}...")
        time.sleep(0.1)

    logger.info("所有上下文已自动退出")


async def demo_async_context_managers():
    print_section("2. 异步上下文管理器演示 (Async Context Managers)")

    test_file = "test_async_file.txt"
    create_test_file(test_file, 300)

    logger.info("\n--- 2.1 AsyncSafeFileContext: 异步文件读写 ---")
    async with AsyncSafeFileContext(test_file, 'r') as f:
        content = await f.read(100)
        logger.info(f"异步读取内容 (前100字符): {content[:50]}...")

    logger.info("\n--- 2.2 AsyncTimerContext: 异步计时器 ---")
    async with AsyncTimerContext("异步计算任务") as timer:
        await asyncio.sleep(0.3)
        result = sum(range(500000))
        logger.info(f"计算结果: sum(500000) = {result}")
    logger.info(f"异步总耗时: {timer.elapsed:.6f} 秒")

    logger.info("\n--- 2.3 AsyncMemoryMonitorContext: 异步内存监控 ---")
    async with AsyncMemoryMonitorContext("异步内存测试"):
        big_list = []
        for i in range(5000):
            big_list.append(str(i) * 50)
        logger.info(f"异步创建了 {len(big_list)} 个字符串对象")

    logger.info("\n--- 2.4 AsyncLockContext: 异步锁上下文 ---")
    async_lock = asyncio.Lock()
    shared_async_counter = [0]

    async def async_increment():
        async with AsyncLockContext(async_lock):
            for _ in range(500):
                shared_async_counter[0] += 1

    tasks = [async_increment() for _ in range(4)]
    await asyncio.gather(*tasks)
    logger.info(f"异步计数器最终值 (预期 2000): {shared_async_counter[0]}")

    logger.info("\n--- 2.5 AsyncDatabaseConnectionPool: 异步数据库连接池 ---")
    async_pool = AsyncDatabaseConnectionPool(max_connections=2)

    async with AsyncDatabaseConnectionContext(async_pool) as conn1:
        result1 = await conn1.execute("SELECT * FROM async_users")
        logger.info(f"异步查询结果: {result1}")

    logger.info(f"异步连接池状态 - 可用: {len(async_pool._available)}, 池中: {len(async_pool._pool)}")

    logger.info("\n--- 2.6 AsyncNestedContextManager: 异步多层上下文嵌套 ---")
    async with AsyncNestedContextManager("异步多层上下文") as stack:
        ctx1 = await stack.enter_context(AsyncTimerContext("异步嵌套计时器"))
        ctx2 = await stack.enter_context(AsyncSafeFileContext(test_file, 'r'))

        logger.info("异步多层上下文已进入，执行业务逻辑...")
        content = await ctx2.read(50)
        logger.info(f"异步读取内容: {content[:30]}...")
        await asyncio.sleep(0.1)

    logger.info("异步多层上下文已全部退出")


def demo_iterators():
    print_section("3. 迭代器演示 (Iterators)")

    test_file = "test_large_file.txt"
    create_test_file(test_file, 5000)

    logger.info("\n--- 3.1 MemoryEfficientIterator: 大文件惰性行级迭代 ---")
    total_lines = 0
    with MemoryEfficientIterator(test_file) as it:
        for line in it:
            total_lines += 1
            if total_lines % 1000 == 0:
                logger.info(f"已处理 {total_lines} 行")

    logger.info(f"总处理行数: {total_lines}")

    logger.info("\n--- 3.2 PaginationIterator: 分页迭代 ---")
    data = list(range(1, 101))
    pager = PaginationIterator(data, page_size=10)

    for page in pager:
        logger.info(f"第 {pager.current_page}/{pager.total_pages} 页: {page[:3]}...{page[-3:]}")

    logger.info("\n重置分页器...")
    pager.reset()
    first_page = next(pager)
    logger.info(f"重置后第一页: {first_page}")

    logger.info("\n--- 3.3 FilterDedupIterator: 过滤去重迭代 ---")
    raw_data = [1, 2, 2, 3, 4, 4, 5, 6, 6, 6, 7, 8, 9, 9, 10]

    def is_even(x):
        return x % 2 == 0

    filtered = list(FilterDedupIterator(
        raw_data,
        filter_func=is_even
    ))
    logger.info(f"过滤去重前: {raw_data}")
    logger.info(f"过滤去重后 (仅偶数): {filtered}")

    dedup_iterator = FilterDedupIterator(raw_data)
    list(dedup_iterator)
    stats = dedup_iterator.get_stats()
    logger.info(f"统计信息: {stats}")

    logger.info("\n--- 3.4 StatefulIterator: 带状态监控的迭代器 ---")
    data = list(range(1, 51))
    stateful = StatefulIterator(data, "监控迭代器")

    stateful.log_status()

    collected = []
    for item in stateful:
        collected.append(item)
        if len(collected) == 20:
            stateful.pause()
            stateful.log_status()
            logger.info("当前已收集前20个元素")
            stateful.resume()
            break

    stateful.log_status()
    logger.info(f"已收集: {collected[:5]}...{collected[-5:]}")

    logger.info("\n--- 3.5 BatchIterator: 批量迭代 ---")
    data = list(range(1, 105))
    batch_it = BatchIterator(data, batch_size=20)

    for batch in batch_it:
        logger.info(f"批次: {batch[:2]}...{batch[-2:]} (共 {len(batch)} 个)")

    logger.info("\n--- 3.6 CombinedIterator: 组合迭代器 ---")
    it1 = iter(range(1, 6))
    it2 = iter(["a", "b", "c"])
    it3 = iter([100, 200])

    combined = CombinedIterator(it1, it2, it3, name="组合测试")
    result = list(combined)
    logger.info(f"组合迭代结果: {result}")


async def demo_async_iterators():
    print_section("4. 异步迭代器演示 (Async Iterators)")

    test_file = "test_async_iter.txt"
    create_test_file(test_file, 200)

    logger.info("\n--- 4.1 AsyncFileIterator: 异步文件迭代器 ---")
    total_lines = 0
    async with AsyncFileIterator(test_file) as it:
        async for line in it:
            total_lines += 1
            if total_lines % 50 == 0:
                logger.info(f"异步已处理 {total_lines} 行")

    logger.info(f"异步总处理行数: {total_lines}")

    logger.info("\n--- 4.2 AsyncListIterator: 异步列表迭代器 ---")
    data = list(range(1, 21))
    async_it = AsyncListIterator(data, name="异步列表")

    collected = []
    async for item in async_it:
        collected.append(item)
        if len(collected) % 5 == 0:
            logger.info(f"异步迭代进度: {collected[-5:]}")

    logger.info(f"异步列表迭代完成: {collected[:5]}...{collected[-5:]}")

    logger.info("\n--- 4.3 AsyncPaginationIterator: 异步分页迭代器 ---")
    data = list(range(1, 51))
    async_pager = AsyncPaginationIterator(data, page_size=10, name="异步分页")

    async for page in async_pager:
        logger.info(f"异步第 {async_pager.state.current_index}/{async_pager.state.total_items} 页: {page[:3]}...")

    logger.info("\n--- 4.4 AsyncRateLimitedIterator: 异步限速迭代器 ---")
    data = list(range(1, 11))
    limited = AsyncRateLimitedIterator(
        data,
        rate=3,
        interval=0.1,
        name="异步限速"
    )

    start_time = time.time()
    items = []
    async for item in limited:
        elapsed = time.time() - start_time
        items.append(item)
        logger.info(f"异步获取: {item}, 已用时间: {elapsed:.3f}秒")

    logger.info(f"异步限速迭代完成: {items}")

    logger.info("\n--- 4.5 便捷工厂函数: create_iterator_with_checkpoint ---")
    cp_iter = create_iterator_with_checkpoint(
        range(1, 101),
        checkpoint_file="factory_checkpoint.json",
        checkpoint_interval=20
    )

    collected = []
    for item in cp_iter:
        collected.append(item)
        if len(collected) == 50:
            logger.info(f"迭代到第 {len(collected)} 个，保存检查点")
            cp_iter.save_checkpoint()
            break

    logger.info(f"检查点迭代器状态: current_index={cp_iter.state.current_index}")

    if os.path.exists("factory_checkpoint.json"):
        os.remove("factory_checkpoint.json")


def demo_checkpoint_iterators():
    print_section("5. 断点续传迭代器演示 (Checkpoint & Persistent Iterators)")

    state_file = "iterator_state.json"
    if os.path.exists(state_file):
        os.remove(state_file)

    logger.info("\n--- 5.1 IteratorState: 迭代器状态数据类 ---")
    state = IteratorState(
        name="测试状态",
        current_index=100,
        total_items=1000,
        error_count=2,
        last_error="测试错误"
    )
    logger.info(f"创建状态: current_index={state.current_index}, progress={state.progress:.2%}")
    logger.info(f"状态字典: {state.to_dict()}")

    state.save(state_file)
    logger.info(f"状态已保存到: {state_file}")

    loaded_state = IteratorState.load(state_file)
    logger.info(f"从文件加载状态: current_index={loaded_state.current_index}, name={loaded_state.name}")

    logger.info("\n--- 5.2 CheckpointIterator: 带断点续传的迭代器 ---")
    data = list(range(1, 101))
    cp_iter = CheckpointIterator(
        data,
        checkpoint_interval=20,
        state_file="checkpoint_state.json",
        name="断点测试"
    )

    collected = []
    for i, item in enumerate(cp_iter):
        collected.append(item)
        if i == 49:
            logger.info(f"迭代到第 {i+1} 个元素，模拟程序中断...")
            break

    logger.info(f"已收集: {collected[:5]}...{collected[-5:]} (共 {len(collected)} 个)")
    logger.info(f"迭代器状态: current_index={cp_iter.state.current_index}")

    logger.info("\n--- 5.3 从断点恢复迭代 ---")
    cp_iter2 = CheckpointIterator(
        data,
        checkpoint_interval=20,
        state_file="checkpoint_state.json",
        name="恢复迭代"
    )

    logger.info(f"恢复时的起始位置: current_index={cp_iter2.state.current_index}")

    remaining = []
    for item in cp_iter2:
        remaining.append(item)

    logger.info(f"恢复后收集: {remaining[:5]}...{remaining[-5:]} (共 {len(remaining)} 个)")
    logger.info(f"总收集: {len(collected) + len(remaining)} 个 (预期 100 个)")

    logger.info("\n--- 5.4 PersistentIteratorWrapper: 持久化迭代器包装类 ---")
    persistent_state_file = "persistent_state.json"
    if os.path.exists(persistent_state_file):
        os.remove(persistent_state_file)

    original_data = list(range(1, 51))
    original_iter = iter(original_data)

    wrapper = PersistentIteratorWrapper(
        original_iter,
        state_file=persistent_state_file,
        name="持久化包装",
        auto_save_interval=5
    )

    logger.info("第一次迭代，模拟中断...")
    first_pass = []
    for i, item in enumerate(wrapper):
        first_pass.append(item)
        if i == 19:
            logger.info(f"中断在第 {i+1} 个元素")
            break

    logger.info(f"第一次收集: {first_pass[-5:]} (共 {len(first_pass)} 个)")
    logger.info(f"状态已保存: current_index={wrapper.state.current_index}")

    logger.info("\n--- 5.5 模拟程序重启，从持久化状态恢复 ---")
    new_original_iter = iter(original_data)
    wrapper2 = PersistentIteratorWrapper(
        new_original_iter,
        state_file=persistent_state_file,
        name="恢复持久化"
    )

    logger.info(f"自动恢复到位置: {wrapper2.state.current_index}")

    second_pass = []
    for item in wrapper2:
        second_pass.append(item)

    logger.info(f"恢复后收集: {second_pass[:5]}...{second_pass[-5:]} (共 {len(second_pass)} 个)")
    logger.info(f"两次总共: {len(first_pass) + len(second_pass)} 个 (预期 50 个)")

    logger.info("\n--- 5.6 手动设置起始位置 ---")
    manual_iter = CheckpointIterator(
        list(range(1, 101)),
        name="手动设置"
    )
    manual_iter.set_position(75)
    logger.info(f"手动设置起始位置: 75")

    manual_collected = []
    for item in manual_iter:
        manual_collected.append(item)

    logger.info(f"从位置75开始迭代: {manual_collected[:5]}...{manual_collected[-5:]} (共 {len(manual_collected)} 个)")

    for f in ["iterator_state.json", "checkpoint_state.json", "persistent_state.json"]:
        if os.path.exists(f):
            os.remove(f)


def demo_concurrent_safety():
    print_section("6. 并发安全压测演示 (Concurrent Safety Stress Test)")

    logger.info("\n--- 6.1 SharedCounter: 线程安全计数器 ---")
    counter = SharedCounter(name="压测计数器")

    def worker(count):
        for _ in range(count):
            counter.increment()

    thread_count = 10
    increments_per_thread = 10000

    logger.info(f"启动 {thread_count} 个线程，每个线程执行 {increments_per_thread} 次递增...")

    start_time = time.time()
    threads = [threading.Thread(target=worker, args=(increments_per_thread,)) for _ in range(thread_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - start_time
    expected = thread_count * increments_per_thread
    actual = counter.value

    logger.info(f"压测完成！")
    logger.info(f"预期值: {expected}")
    logger.info(f"实际值: {actual}")
    logger.info(f"结果: {'通过' if actual == expected else '失败'}")
    logger.info(f"耗时: {elapsed:.4f} 秒")
    logger.info(f"吞吐量: {expected / elapsed:.2f} 操作/秒")

    logger.info("\n--- 6.2 数据库连接池并发压测 ---")
    pool = DatabaseConnectionPool(max_connections=5)
    query_counter = SharedCounter(name="查询计数器")

    def db_worker(queries):
        for _ in range(queries):
            with DatabaseConnectionContext(pool) as conn:
                conn.execute("SELECT * FROM test")
                query_counter.increment()

    db_threads = 20
    queries_per_thread = 500

    logger.info(f"启动 {db_threads} 个线程，每个执行 {queries_per_thread} 次查询，连接池大小: 5...")

    start_time = time.time()
    threads = [threading.Thread(target=db_worker, args=(queries_per_thread,)) for _ in range(db_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - start_time
    total_queries = query_counter.value

    logger.info(f"数据库压测完成！")
    logger.info(f"总查询数: {total_queries}")
    logger.info(f"耗时: {elapsed:.4f} 秒")
    logger.info(f"吞吐量: {total_queries / elapsed:.2f} 查询/秒")
    logger.info(f"连接池使用峰值: {pool.get_stats()['peak_usage']}")

    logger.info("\n--- 6.3 共享迭代器状态并发压测 ---")
    from iterators import IteratorState

    shared_state = IteratorState(name="共享状态")
    state_lock = threading.Lock()

    def state_worker(iterations):
        for i in range(iterations):
            with state_lock:
                shared_state.current_index += 1
                if i % 100 == 0:
                    shared_state.checkpoints.append(shared_state.current_index)

    state_threads = 15
    iterations_per_thread = 5000

    logger.info(f"启动 {state_threads} 个线程，每个执行 {iterations_per_thread} 次状态更新...")

    start_time = time.time()
    threads = [threading.Thread(target=state_worker, args=(iterations_per_thread,)) for _ in range(state_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - start_time
    expected = state_threads * iterations_per_thread

    logger.info(f"状态压测完成！")
    logger.info(f"预期 current_index: {expected}")
    logger.info(f"实际 current_index: {shared_state.current_index}")
    logger.info(f"结果: {'通过' if shared_state.current_index == expected else '失败'}")
    logger.info(f"耗时: {elapsed:.4f} 秒")
    logger.info(f"检查点数量: {len(shared_state.checkpoints)}")

    logger.info("\n--- 6.4 ThreadLockContext 多线程竞争测试 ---")
    lock = threading.Lock()
    race_counter = [0]
    target_value = 100000

    def safe_worker():
        while True:
            with ThreadLockContext(lock):
                if race_counter[0] >= target_value:
                    break
                race_counter[0] += 1

    workers = 5
    logger.info(f"启动 {workers} 个线程竞争更新计数器到 {target_value}...")

    start_time = time.time()
    threads = [threading.Thread(target=safe_worker) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.time() - start_time

    logger.info(f"竞争测试完成！")
    logger.info(f"最终值: {race_counter[0]}")
    logger.info(f"结果: {'通过' if race_counter[0] == target_value else '失败'}")
    logger.info(f"耗时: {elapsed:.4f} 秒")


def demo_performance_comparison():
    print_section("7. 性能对比演示 (Performance Comparison)")

    data_size = 100000
    test_file = "perf_test.txt"

    logger.info(f"\n=== 准备测试数据，大小: {data_size} 项 ===")
    create_test_file(test_file, data_size)

    logger.info("\n--- 7.1 全量加载 vs 惰性迭代: 内存对比 ---")
    logger.info("\n[测试1] 全量加载所有数据到内存...")

    with MemoryMonitorContext("全量加载"):
        with TimerContext("全量加载耗时") as full_timer:
            with open(test_file, 'r', encoding='utf-8') as f:
                all_lines = f.readlines()
                processed = len(all_lines)
                logger.info(f"已加载 {processed} 行到内存")

    full_memory_stats = {
        'elapsed': full_timer.elapsed,
        'items': processed
    }

    logger.info("\n[测试2] 惰性迭代处理（不全部加载）...")

    with MemoryMonitorContext("惰性迭代"):
        with TimerContext("惰性迭代耗时") as lazy_timer:
            processed = 0
            with open(test_file, 'r', encoding='utf-8') as f:
                for line in f:
                    processed += 1
                    if processed % 10000 == 0:
                        pass

            logger.info(f"已惰性处理 {processed} 行")

    lazy_memory_stats = {
        'elapsed': lazy_timer.elapsed,
        'items': processed
    }

    logger.info("\n" + "-" * 60)
    logger.info("内存对比结果:")
    logger.info(f"  全量加载 - 耗时: {full_memory_stats['elapsed']:.4f}s")
    logger.info(f"  惰性迭代 - 耗时: {lazy_memory_stats['elapsed']:.4f}s")
    logger.info("(查看上方日志中的 '峰值内存' 进行比较)")
    logger.info("-" * 60)

    logger.info("\n--- 7.2 普通迭代 vs 带检查点迭代: 性能开销对比 ---")
    test_data = list(range(1, 50001))

    logger.info("\n[测试1] 普通迭代...")
    with TimerContext("普通迭代") as normal_timer:
        normal_count = 0
        for item in test_data:
            normal_count += 1
            if normal_count % 10000 == 0:
                pass

    logger.info(f"普通迭代完成: {normal_count} 项, 耗时: {normal_timer.elapsed:.4f}s")

    logger.info("\n[测试2] 带检查点迭代（每100项保存）...")
    cp_iter = CheckpointIterator(
        test_data,
        checkpoint_interval=100,
        name="性能测试"
    )

    with TimerContext("检查点迭代") as cp_timer:
        cp_count = 0
        for item in cp_iter:
            cp_count += 1
            if cp_count % 10000 == 0:
                pass

    logger.info(f"检查点迭代完成: {cp_count} 项, 耗时: {cp_timer.elapsed:.4f}s")

    logger.info("\n" + "-" * 60)
    logger.info("检查点开销对比结果:")
    logger.info(f"  普通迭代  - 耗时: {normal_timer.elapsed:.4f}s, 速度: {normal_count/normal_timer.elapsed:.2f} 项/s")
    logger.info(f"  检查点迭代- 耗时: {cp_timer.elapsed:.4f}s, 速度: {cp_count/cp_timer.elapsed:.2f} 项/s")
    logger.info(f"  相对开销: {((cp_timer.elapsed - normal_timer.elapsed) / normal_timer.elapsed * 100):.2f}%")
    logger.info("-" * 60)

    logger.info("\n--- 7.3 同步处理 vs 并行处理: 速度对比 ---")
    process_data = list(range(1, 501))

    def heavy_process(x):
        result = 0
        for i in range(1000):
            result += (x * i) % 1000
        return result

    logger.info("\n[测试1] 同步处理（单线程）...")
    with TimerContext("同步处理") as sync_timer:
        sync_results = []
        for item in process_data:
            sync_results.append(heavy_process(item))

    logger.info(f"同步处理完成: {len(sync_results)} 项, 耗时: {sync_timer.elapsed:.4f}s")

    logger.info("\n[测试2] 并行处理（4线程）...")
    parallel_processor = ParallelProcessor(max_workers=4, name="并行测试")

    with TimerContext("并行处理") as parallel_timer:
        parallel_results = list(parallel_processor.process(iter(process_data), heavy_process))

    logger.info(f"并行处理完成: {len(parallel_results)} 项, 耗时: {parallel_timer.elapsed:.4f}s")

    speedup = sync_timer.elapsed / parallel_timer.elapsed if parallel_timer.elapsed > 0 else 0

    logger.info("\n" + "-" * 60)
    logger.info("并行处理对比结果:")
    logger.info(f"  同步处理 - 耗时: {sync_timer.elapsed:.4f}s")
    logger.info(f"  并行处理 - 耗时: {parallel_timer.elapsed:.4f}s")
    logger.info(f"  加速比: {speedup:.2f}x")
    logger.info("-" * 60)


def demo_generators():
    print_section("8. 生成器演示 (Generators)")

    logger.info("\n--- 8.1 DataPipeline: 数据流水线 ---")

    def add_one(x):
        return x + 1

    def multiply_two(x):
        return x * 2

    def to_string(x):
        return f"Result: {x}"

    pipeline = DataPipeline("测试流水线")
    pipeline.add_stage(add_one)
    pipeline.add_stage(multiply_two)
    pipeline.add_stage(to_string)

    data = iter(range(1, 6))
    results = list(pipeline.process(data))
    logger.info(f"流水线输入: [1, 2, 3, 4, 5]")
    logger.info(f"流水线输出: {results}")

    stats = pipeline.get_stats()
    logger.info(f"流水线统计: {stats}")

    logger.info("\n--- 8.2 data_pipeline_builder: 流水线构建器函数 ---")
    simple_pipeline = data_pipeline_builder(
        lambda x: x ** 2,
        lambda x: x / 2,
        lambda x: f"Value: {x}"
    )

    data = iter(range(1, 6))
    results = list(simple_pipeline(data))
    logger.info(f"构建器流水线输出: {results}")

    logger.info("\n--- 8.3 RateLimiter: 限速生成器 (快速演示) ---")
    data = iter(range(1, 6))

    logger.info("启动限速器 (5个/0.1秒，实际快速演示)...")
    start = time.time()
    results = []
    for item in rate_limited(data, rate=2, interval=0.05):
        results.append(item)
        elapsed = time.time() - start
        logger.info(f"获取: {item}, 已用时间: {elapsed:.3f}秒")

    logger.info(f"限速生成器结果: {results}")

    logger.info("\n--- 8.4 infinite_counter: 无限计数器 ---")
    counter = infinite_counter(start=1, step=2, name="奇数计数器")
    results = []
    for i, num in enumerate(counter):
        results.append(num)
        if i >= 9:
            break
    logger.info(f"前10个奇数: {results}")

    logger.info("\n--- 8.5 infinite_fibonacci: 无限斐波那契序列 ---")
    fib = infinite_fibonacci("斐波那契")
    results = []
    for i, num in enumerate(fib):
        results.append(num)
        if i >= 15:
            break
    logger.info(f"前16个斐波那契数: {results}")

    logger.info("\n--- 8.6 infinite_prime: 无限素数序列 ---")
    primes = infinite_prime("素数生成器")
    results = []
    for i, num in enumerate(primes):
        results.append(num)
        if i >= 14:
            break
    logger.info(f"前15个素数: {results}")

    logger.info("\n--- 8.7 batch_generator: 批量生成器 ---")
    data = range(1, 107)
    batches = list(batch_generator(data, batch_size=15))
    logger.info(f"批量数量: {len(batches)}")
    for i, batch in enumerate(batches):
        logger.info(f"批次 {i+1}: {batch[:2]}...{batch[-2:]} (size={len(batch)})")

    logger.info("\n--- 8.8 sliding_window: 滑动窗口生成器 ---")
    data = range(1, 11)
    windows = list(sliding_window(data, window_size=3))
    logger.info(f"输入序列: {list(range(1, 11))}")
    logger.info(f"滑动窗口 (size=3): {windows}")

    logger.info("\n--- 8.9 transform_pipeline: 转换流水线 ---")
    data = iter(range(1, 8))

    def transform1(x):
        return x * 10

    def transform2(x):
        return x + 5

    def transform3(x):
        return str(x) + "!"

    results = list(transform_pipeline(data, transform1, transform2, transform3))
    logger.info(f"转换流水线输出: {results}")


async def demo_async_generators():
    print_section("9. 异步生成器演示 (Async Generators)")

    logger.info("\n--- 9.1 AsyncDataPipeline: 异步数据流水线 ---")

    async def async_square(x):
        await asyncio.sleep(0.01)
        return x * x

    def sync_multiply(x):
        return x * 2

    async_pipeline = AsyncDataPipeline("异步流水线测试")
    async_pipeline.add_stage(async_square)
    async_pipeline.add_stage(sync_multiply)

    async def data_source():
        for i in range(1, 6):
            yield i
            await asyncio.sleep(0.001)

    results = []
    async for item in async_pipeline.process(data_source()):
        results.append(item)

    logger.info(f"异步流水线输入: [1, 2, 3, 4, 5]")
    logger.info(f"异步流水线输出 (先平方再乘2): {results}")

    logger.info("\n--- 9.2 async_rate_limited: 异步限速生成器 ---")

    async def async_data():
        for i in range(1, 11):
            yield i

    start_time = time.time()
    results = []
    async for item in async_rate_limited(async_data(), rate=3, interval=0.05):
        elapsed = time.time() - start_time
        results.append(item)
        logger.info(f"异步获取: {item}, 已用时间: {elapsed:.3f}秒")

    logger.info(f"异步限速生成器结果: {results}")

    logger.info("\n--- 9.3 AsyncPausableGenerator: 异步可暂停生成器 ---")

    async_gen = AsyncPausableGenerator(name="异步可暂停")
    async_gen.feed(range(1, 21))

    results = []
    async for item in async_gen.generate():
        results.append(item)
        if len(results) == 10:
            logger.info(f"暂停在第 {len(results)} 个元素...")
            await async_gen.pause()
            await asyncio.sleep(0.05)
            await async_gen.resume()
            logger.info("恢复迭代...")

    logger.info(f"异步可暂停生成器结果: {results[:5]}...{results[-5:]} (共 {len(results)} 个)")

    logger.info("\n--- 9.4 async_batch_generator: 异步批量生成器 ---")

    async def big_data():
        for i in range(1, 53):
            yield i

    batches = []
    async for batch in async_batch_generator(big_data(), batch_size=10):
        batches.append(batch)
        logger.info(f"异步批次: {batch[:2]}...{batch[-2:]} (size={len(batch)})")

    logger.info(f"异步批量数量: {len(batches)}")

    logger.info("\n--- 9.5 async_sliding_window: 异步滑动窗口 ---")

    async def window_data():
        for i in range(1, 11):
            yield i

    windows = []
    async for window in async_sliding_window(window_data(), window_size=4):
        windows.append(window)

    logger.info(f"异步滑动窗口 (size=4): {windows}")

    logger.info("\n--- 9.6 AsyncParallelProcessor: 异步并行处理器 ---")

    async def slow_operation(x):
        await asyncio.sleep(0.02)
        return x * x

    async def async_input():
        for i in range(1, 21):
            yield i

    async_processor = AsyncParallelProcessor(max_concurrent=4, name="异步并行")

    with TimerContext("异步并行处理") as timer:
        results = []
        async for result in async_processor.process(async_input(), slow_operation):
            results.append(result)

    logger.info(f"异步并行处理结果: {results[:5]}...{results[-5:]} (共 {len(results)} 个)")
    logger.info(f"异步并行耗时: {timer.elapsed:.4f} 秒")

    logger.info("\n[对比: 同步顺序处理]")
    with TimerContext("同步顺序处理") as sync_timer:
        sync_results = []
        for i in range(1, 21):
            await slow_operation(i)
            sync_results.append(i * i)

    logger.info(f"同步顺序耗时: {sync_timer.elapsed:.4f} 秒")
    logger.info(f"异步并行加速比: {sync_timer.elapsed / timer.elapsed:.2f}x")


def demo_mixed_scenarios():
    print_section("10. 混合使用场景演示 (Mixed Scenarios)")

    logger.info("\n--- 10.1 上下文 + 迭代器: 处理大文件 ---")
    test_file = "test_large_file.txt"
    if not os.path.exists(test_file):
        create_test_file(test_file, 2000)

    with TimerContext("大文件处理总耗时"):
        with SafeFileContext(test_file, 'r') as f:
            lines = f.readlines()

        logger.info(f"一次性读取所有行，行数: {len(lines)}")

    with TimerContext("惰性迭代处理总耗时"):
        line_count = 0
        char_count = 0
        with MemoryEfficientIterator(test_file) as it:
            for line in it:
                line_count += 1
                char_count += len(line)

        logger.info(f"惰性迭代处理，行数: {line_count}")
        logger.info(f"总字符数: {char_count}")

    logger.info("\n--- 10.2 迭代器 + 生成器: 数据处理流水线 ---")

    def create_data():
        for i in range(1, 101):
            yield {"id": i, "value": i * 2, "category": i % 3}

    logger.info("创建数据迭代器...")

    with TimerContext("流水线执行时间"):
        data = create_data()
        results = []

        for item in data:
            if item["category"] == 0:
                val = item["value"]
                squared = val ** 2
                formatted = f"Result: {squared}"
                results.append(formatted)

        logger.info(f"处理结果数量: {len(results)}")
        logger.info(f"前5个结果: {results[:5]}")

    logger.info("\n--- 10.3 多层上下文嵌套 (使用 ExitStack) ---")
    with NestedContextManager("业务处理") as stack:
        timer = stack.enter_context(TimerContext("业务总耗时"))
        memory = stack.enter_context(MemoryMonitorContext("业务内存监控"))
        exception = stack.enter_context(ExceptionHandlerContext("业务异常保护"))

        logger.info("多层上下文已全部进入，开始执行业务逻辑...")

        data = list(range(1, 101))
        pager = PaginationIterator(data, page_size=20)

        for page in pager:
            logger.info(f"处理第 {pager.current_page} 页数据，共 {len(page)} 条")

            pipeline = data_pipeline_builder(
                lambda x: x + 100,
                lambda x: x * 2
            )

            processed = list(pipeline(iter(page)))
            logger.info(f"处理结果示例: {processed[:3]}...")

        time.sleep(0.1)

        logger.info("业务逻辑执行完成")

    logger.info(f"多层上下文全部退出，总耗时: {timer.elapsed:.6f} 秒")

    logger.info("\n--- 10.4 综合场景: 上下文 + 迭代器 + 生成器 ---")
    test_file = "test_comprehensive.txt"

    logger.info("创建综合测试数据...")
    with SafeFileContext(test_file, 'w') as f:
        for i in range(1, 1001):
            f.write(f"Record {i}: value={i * 10}, category={i % 5}\n")

    logger.info("开始综合处理流程...")

    with TimerContext("综合处理总耗时") as total_timer:
        with MemoryMonitorContext("综合处理内存"):
            record_count = 0
            total_value = 0
            category_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

            with MemoryEfficientIterator(test_file) as lines:
                for line in lines:
                    if not line:
                        continue

                    try:
                        value_part = line.split("value=")[1].split(",")[0]
                        category_part = line.split("category=")[1]

                        value = int(value_part)
                        category = int(category_part)

                        total_value += value
                        if category in category_counts:
                            category_counts[category] += 1
                        record_count += 1

                    except Exception as e:
                        logger.warning(f"解析行失败: {line[:50]}... 错误: {e}")

    logger.info(f"\n综合处理完成！")
    logger.info(f"总记录数: {record_count}")
    logger.info(f"总value值: {total_value}")
    logger.info(f"各category数量: {category_counts}")
    logger.info(f"总耗时: {total_timer.elapsed:.6f} 秒")

    try:
        os.remove(test_file)
        logger.info(f"临时文件已清理: {test_file}")
    except:
        pass


def cleanup():
    print_section("11. 清理临时文件")

    files_to_remove = [
        "test_file.txt",
        "test_large_file.txt",
        "test_comprehensive.txt",
        "test_async_file.txt",
        "test_async_iter.txt",
        "perf_test.txt"
    ]

    for file in files_to_remove:
        if os.path.exists(file):
            try:
                os.remove(file)
                logger.info(f"已删除: {file}")
            except Exception as e:
                logger.warning(f"删除失败 {file}: {e}")
        else:
            logger.info(f"文件不存在，跳过: {file}")


async def run_async_demos():
    await demo_async_context_managers()
    await demo_async_iterators()
    await demo_async_generators()


def main():
    print("\n" + "#" * 80)
    print("#    企业级 Python 上下文管理器 & 迭代器 & 生成器工具库演示")
    print("#    Enterprise Python Context Manager & Iterator & Generator Toolkit Demo")
    print("#")
    print("#    第二阶段增强功能:")
    print("#    - 异步支持 (Async Context/Iterator/Generator)")
    print("#    - 断点续传 (Checkpoint Iterator)")
    print("#    - 持久化迭代器 (Persistent Iterator Wrapper)")
    print("#    - 并发安全压测 (Concurrent Stress Test)")
    print("#    - 性能对比演示 (Performance Comparison)")
    print("#" * 80)
    logger.info("开始运行演示程序...")

    demo_context_managers()
    asyncio.run(run_async_demos())
    demo_iterators()
    demo_checkpoint_iterators()
    demo_concurrent_safety()
    demo_performance_comparison()
    demo_generators()
    demo_mixed_scenarios()
    cleanup()

    print("\n" + "#" * 80)
    print("#    演示程序运行完成！")
    print("#    请查看上方日志了解详细执行过程")
    print("#" * 80)
    logger.info("演示程序运行完成！")


if __name__ == "__main__":
    main()
