
def _version_repo_impl(repository_ctx):
    version_path = repository_ctx.path(repository_ctx.attr.version_file)

    if not version_path.exists:
        fail("Error: VERSION file not found at {}".format(version_path))

    content = repository_ctx.read(version_path).strip()

    parts = content.split(".")

    if len(parts) != 3:
        fail("Invalid version format: '{}'. Expected X.Y.Z (e.g., 1.2.3)".format(content))

    for i, part in enumerate(parts):
        if not part.isdigit():
            fail("Invalid version part: '{}'. All parts must be integers.".format(part))

    version_major = parts[0]
    version_minor = parts[1]
    version_fix = parts[2]

    # 6. 打印状态信息 (对应 message(STATUS))
    # 注意：这会在 bazel sync 或构建开始时的配置阶段输出
    print("In memfabric BUILD_FROM_MEMCACHE: {}, version: {}.".format(
        repository_ctx.attr.build_from_memcache,
        content
    ))
    print("VERSION_MAJOR = {}, VERSION_MINOR = {}, VERSION_FIX = {}".format(
        version_major, version_minor, version_fix
    ))

    git_path = repository_ctx.which("git")
    commit_id = "empty"
    print(version_path.dirname)
    if git_path:
        git_path_str = ""
        if hasattr(git_path, "path"):
            git_path_str = git_path.path
        else:
            git_path_str = git_path
        result = repository_ctx.execute(
            [git_path_str, "-C", version_path.dirname, "rev-parse", "HEAD"],
            quiet = False,
        )

        if result.return_code == 0:
            commit_id = result.stdout.strip()
        else:
            commit_id = "empty"
    else:
        commit_id = "empty"

    print("GIT_LAST_COMMIT = {}".format(commit_id))

    build_content = """
load("@rules_cc//cc:defs.bzl", "cc_library")

cc_library(
    name = "version_info",
    hdrs = [],
    defines = [
    'PROJECT_VERSION_RAW={version}',
    'VERSION_MAJOR={major}',
    'VERSION_MINOR={minor}',
    'VERSION_FIX={fix}',
    'GIT_LAST_COMMIT={commit}',
    ],
    copts = [],
    visibility = ["//visibility:public"],
)
""".format(
        version=content,
        major=version_major,
        minor=version_minor,
        fix=version_fix,
        commit=commit_id,
    )

    repository_ctx.file("BUILD.bazel", build_content)

version_repo = repository_rule(
    implementation = _version_repo_impl,
    attrs = {
        "version_file": attr.label(default = "//:VERSION"),
        "build_from_memcache": attr.string(default = "false"),
    },
    local = True,
    environ = ["PATH"], # 依赖 PATH 环境变量来查找 git
)
