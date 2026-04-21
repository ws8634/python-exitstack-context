import sys
import os
import time
import logging
import tracemalloc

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
    NestedContextManager
)

from iterators import (
    LargeFileIterator,
    PaginationIterator,
    FilterDedupIterator,
    StatefulIterator,
    BatchIterator,
    MemoryEfficientIterator,
    CombinedIterator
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
    sliding_window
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
    import threading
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


def demo_iterators():
    print_section("2. 迭代器演示 (Iterators)")

    test_file = "test_large_file.txt"
    create_test_file(test_file, 5000)

    logger.info("\n--- 2.1 MemoryEfficientIterator: 大文件惰性行级迭代 ---")
    total_lines = 0
    with MemoryEfficientIterator(test_file) as it:
        for line in it:
            total_lines += 1
            if total_lines % 1000 == 0:
                logger.info(f"已处理 {total_lines} 行")

    logger.info(f"总处理行数: {total_lines}")

    logger.info("\n--- 2.2 PaginationIterator: 分页迭代 ---")
    data = list(range(1, 101))
    pager = PaginationIterator(data, page_size=10)

    for page in pager:
        logger.info(f"第 {pager.current_page}/{pager.total_pages} 页: {page[:3]}...{page[-3:]}")

    logger.info("\n重置分页器...")
    pager.reset()
    first_page = next(pager)
    logger.info(f"重置后第一页: {first_page}")

    logger.info("\n--- 2.3 FilterDedupIterator: 过滤去重迭代 ---")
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

    logger.info("\n--- 2.4 StatefulIterator: 带状态监控的迭代器 ---")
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

    logger.info("\n--- 2.5 BatchIterator: 批量迭代 ---")
    data = list(range(1, 105))
    batch_it = BatchIterator(data, batch_size=20)

    for batch in batch_it:
        logger.info(f"批次: {batch[:2]}...{batch[-2:]} (共 {len(batch)} 个)")

    logger.info("\n--- 2.6 CombinedIterator: 组合迭代器 ---")
    it1 = iter(range(1, 6))
    it2 = iter(["a", "b", "c"])
    it3 = iter([100, 200])

    combined = CombinedIterator(it1, it2, it3, name="组合测试")
    result = list(combined)
    logger.info(f"组合迭代结果: {result}")


def demo_generators():
    print_section("3. 生成器演示 (Generators)")

    logger.info("\n--- 3.1 DataPipeline: 数据流水线 ---")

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

    logger.info("\n--- 3.2 data_pipeline_builder: 流水线构建器函数 ---")
    simple_pipeline = data_pipeline_builder(
        lambda x: x ** 2,
        lambda x: x / 2,
        lambda x: f"Value: {x}"
    )

    data = iter(range(1, 6))
    results = list(simple_pipeline(data))
    logger.info(f"构建器流水线输出: {results}")

    logger.info("\n--- 3.3 RateLimiter: 限速生成器 (快速演示) ---")
    data = iter(range(1, 6))

    logger.info("启动限速器 (5个/0.1秒，实际快速演示)...")
    start = time.time()
    results = []
    for item in rate_limited(data, rate=2, interval=0.05):
        results.append(item)
        elapsed = time.time() - start
        logger.info(f"获取: {item}, 已用时间: {elapsed:.3f}秒")

    logger.info(f"限速生成器结果: {results}")

    logger.info("\n--- 3.4 infinite_counter: 无限计数器 ---")
    counter = infinite_counter(start=1, step=2, name="奇数计数器")
    results = []
    for i, num in enumerate(counter):
        results.append(num)
        if i >= 9:
            break
    logger.info(f"前10个奇数: {results}")

    logger.info("\n--- 3.5 infinite_fibonacci: 无限斐波那契序列 ---")
    fib = infinite_fibonacci("斐波那契")
    results = []
    for i, num in enumerate(fib):
        results.append(num)
        if i >= 15:
            break
    logger.info(f"前16个斐波那契数: {results}")

    logger.info("\n--- 3.6 infinite_prime: 无限素数序列 ---")
    primes = infinite_prime("素数生成器")
    results = []
    for i, num in enumerate(primes):
        results.append(num)
        if i >= 14:
            break
    logger.info(f"前15个素数: {results}")

    logger.info("\n--- 3.7 batch_generator: 批量生成器 ---")
    data = range(1, 107)
    batches = list(batch_generator(data, batch_size=15))
    logger.info(f"批量数量: {len(batches)}")
    for i, batch in enumerate(batches):
        logger.info(f"批次 {i+1}: {batch[:2]}...{batch[-2:]} (size={len(batch)})")

    logger.info("\n--- 3.8 sliding_window: 滑动窗口生成器 ---")
    data = range(1, 11)
    windows = list(sliding_window(data, window_size=3))
    logger.info(f"输入序列: {list(data)}")
    logger.info(f"滑动窗口 (size=3): {windows}")

    logger.info("\n--- 3.9 transform_pipeline: 转换流水线 ---")
    data = iter(range(1, 8))

    def transform1(x):
        return x * 10

    def transform2(x):
        return x + 5

    def transform3(x):
        return str(x) + "!"

    results = list(transform_pipeline(data, transform1, transform2, transform3))
    logger.info(f"转换流水线输出: {results}")


def demo_mixed_scenarios():
    print_section("4. 混合使用场景演示 (Mixed Scenarios)")

    logger.info("\n--- 4.1 上下文 + 迭代器: 处理大文件 ---")
    test_file = "test_large_file.txt"
    if not os.path.exists(test_file):
        create_test_file(test_file, 2000)

    with TimerContext("大文件处理总耗时"):
        with SafeFileContext(test_file, 'r') as f:
            lines = f.readlines()

        logger.info(f"一次性读取所有行，行数: {len(lines)}")
        logger.info(f"内存占用 (粗略): {sys.getsizeof(lines) + sum(sys.getsizeof(l) for l in lines[:100])} bytes")

    with TimerContext("惰性迭代处理总耗时"):
        line_count = 0
        char_count = 0
        with MemoryEfficientIterator(test_file) as it:
            for line in it:
                line_count += 1
                char_count += len(line)

        logger.info(f"惰性迭代处理，行数: {line_count}")
        logger.info(f"总字符数: {char_count}")

    logger.info("\n--- 内存对比演示 ---")
    logger.info("方式1: 一次性读取全部数据 (使用 MemoryMonitorContext 监控)")
    with MemoryMonitorContext("一次性读取"):
        with open(test_file, 'r') as f:
            all_content = f.read()
        logger.info(f"读取了 {len(all_content)} 字符")

    logger.info("\n方式2: 逐行惰性读取 (使用 MemoryMonitorContext 监控)")
    with MemoryMonitorContext("逐行读取"):
        line_count = 0
        with open(test_file, 'r') as f:
            for line in f:
                line_count += 1
                if line_count % 500 == 0:
                    pass
        logger.info(f"读取了 {line_count} 行")

    logger.info("\n--- 4.2 迭代器 + 生成器: 数据处理流水线 ---")

    def create_data():
        for i in range(1, 101):
            yield {"id": i, "value": i * 2, "category": i % 3}

    logger.info("创建数据迭代器...")
    data_iterator = create_data()

    def filter_category_0(item):
        return item["category"] == 0

    def extract_value(item):
        return item["value"]

    def square_value(x):
        return x ** 2

    def format_result(x):
        return f"Processed: {x}"

    pipeline = DataPipeline("数据处理流水线")
    pipeline.add_stage(lambda item: item if item["category"] == 0 else None)
    pipeline.add_stage(lambda x: x["value"] if x else None)

    logger.info("执行完整流水线...")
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

    logger.info("\n--- 4.3 多层上下文嵌套 (使用 ExitStack) ---")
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

    logger.info("\n--- 4.4 综合场景: 上下文 + 迭代器 + 生成器 ---")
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
    print_section("5. 清理临时文件")

    files_to_remove = [
        "test_file.txt",
        "test_large_file.txt",
        "test_comprehensive.txt"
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


def main():
    print("\n" + "#" * 80)
    print("#    企业级 Python 上下文管理器 & 迭代器 & 生成器工具库演示")
    print("#    Enterprise Python Context Manager & Iterator & Generator Toolkit Demo")
    print("#" * 80)
    logger.info("开始运行演示程序...")

    demo_context_managers()
    demo_iterators()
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
